
import json
import re
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path("geosync_batch")
CASES = ROOT / "cases"
OUT = CASES / "control"
OUT.mkdir(parents=True, exist_ok=True)

FPS = 30

edges = np.load("mesh_edges.npy")

manifest = json.loads(
    (ROOT / "counterfactual_manifest.json").read_text()
)

# Handle either a list or a wrapped manifest.
if isinstance(manifest, dict):
    manifest = manifest.get(
        "accepted", manifest.get("items", [])
    )

def read_phones(path):
    text = path.read_text()
    phones = []

    blocks = re.split(r"item \[\d+\]:", text)

    for block in blocks:
        name = re.search(r'name\s*=\s*"([^"]+)"', block)

        if not name or not name.group(1).lower().endswith("phones"):
            continue

        for a, b, phone in re.findall(
            r'intervals \[\d+\]:\s*'
            r'xmin\s*=\s*([\d.]+)\s*'
            r'xmax\s*=\s*([\d.]+)\s*'
            r'text\s*=\s*"([^"]*)"',
            block
        ):
            phones.append((float(a), float(b), phone.lower()))

    return phones


def bilabial(phone):
    return phone.startswith(("m", "p", "b"))


def edge_lengths(v, e):
    return np.linalg.norm(
        v[:, e[:, 0]] - v[:, e[:, 1]],
        axis=-1
    )


stats = Counter()
records = []

for item in manifest:

    clip = item["clip"]

    gt = np.load(
        CASES / "ground_truth" / f"{clip}.npy"
    ).reshape(-1, 5023, 3)

    neg = np.load(
        CASES / "closure" / f"{clip}.npy"
    ).reshape(gt.shape)

    delta = neg - gt

    active = np.flatnonzero(
        np.max(np.abs(delta), axis=(1, 2)) > 1e-10
    )

    if len(active) == 0:
        stats["empty"] += 1
        continue

    first, last = active[0], active[-1]
    D = delta[first:last + 1].copy()
    length = len(D)

    files = list(
        (ROOT / "aligned").rglob(f"{clip}.TextGrid")
    )

    if not files:
        stats["missing_alignment"] += 1
        continue

    phones = read_phones(files[0])

    if not phones:
        stats["missing_phones"] += 1
        continue

    # Identify vertices and edges touched by the intervention.
    changed = np.max(np.abs(D), axis=(0, 2)) > 1e-10
    local_edges = edges[changed[edges].any(axis=1)]

    # Natural edge-length range for the original utterance.
    # Use the full-rate source if available.
    source = ROOT / "meshes60" / f"{clip}.npy"

    ref = (
        np.load(source).reshape(-1, 5023, 3)
        if source.exists()
        else gt
    )

    natural = edge_lengths(ref, local_edges)

    lo = natural.min(axis=0)
    hi = natural.max(axis=0)

    # Find alternative regions that contain speech,
    # without nearby bilabial phonemes.
    candidates = []

    original_region = gt[first:last + 1, changed]

    for start in range(1, len(gt) - length):

        end = start + length - 1

        # Keep clear of the original intervention.
        if start <= last + 5 and end >= first - 5:
            continue

        a = start / FPS
        b = (end + 1) / FPS

        if any(
            bilabial(p) and s < b + 0.05 and e > a - 0.05
            for s, e, p in phones
        ):
            continue

        # Ensure every affected frame belongs to speech.
        labels = []

        for frame in range(start, end + 1):
            t = frame / FPS
            label = next(
                (p for s, e, p in phones if s <= t < e),
                ""
            )
            labels.append(label)

        if any(
            p in ("", "sil", "sp", "spn", "<eps>")
            for p in labels
        ):
            continue

        target_region = gt[start:end + 1, changed]

        # Prefer a geometrically similar original mouth trajectory.
        mismatch = np.sqrt(
            np.mean((target_region - original_region) ** 2)
        )

        candidates.append((mismatch, start, labels))

    candidates.sort(key=lambda x: (x[0], x[1]))
    accepted = False

    for mismatch, start, labels in candidates:

        end = start + length - 1

        modified = gt[start:end + 1] + D

        lengths = edge_lengths(modified, local_edges)

        excess = np.maximum(
            np.maximum(
                lengths / np.maximum(hi, 1e-6),
                lo / np.maximum(lengths, 1e-6)
            ),
            1
        )

        p95 = float(np.percentile(excess, 95))
        maximum = float(excess.max())

        if p95 > 1.10 or maximum > 1.50:
            continue

        control = gt.copy()
        control[start:end + 1] = modified

        np.save(
            OUT / f"{clip}.npy",
            control.reshape(-1, 15069)
        )

        records.append({
            "clip": clip,
            "subject": item["subject"],
            "original_start": int(first),
            "original_end": int(last),
            "control_start": int(start),
            "control_end": int(end),
            "control_phones": sorted(set(labels)),
            "duration_ms": length / FPS * 1000,
            "trajectory_mismatch": float(mismatch),
            "p95_excess": p95,
            "max_excess": maximum,
            "displacement_match_error": float(
                np.max(np.abs(
                    control[start:end + 1]
                    - gt[start:end + 1] - D
                ))
            )
        })

        stats["accepted"] += 1
        accepted = True
        break

    if not accepted:
        stats["no_valid_control"] += 1

    print(clip, "accepted" if accepted else "rejected")

(ROOT / "control_manifest.json").write_text(
    json.dumps(records, indent=2)
)

print("\nSummary:", dict(stats))
