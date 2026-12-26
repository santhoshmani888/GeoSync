import json
import pickle
import re
import shutil
import numpy as np
import trimesh

from pathlib import Path
from scipy import sparse
from scipy.sparse.linalg import spsolve
from collections import Counter

ROOT = Path("geosync_batch")
manifest = json.loads((ROOT / "manifest.json").read_text())

grids = {
    p.stem: p
    for p in (ROOT / "aligned").rglob("*.TextGrid")
}

mouth = np.load("mouth_indices.npy")
edges = np.load("mesh_edges.npy")

template = trimesh.load_mesh(
    "assets/flame_template.ply", process=False
)

with open("assets/flame_static_embedding_68.pkl", "rb") as f:
    emb = pickle.load(f, encoding="latin1")

triangles = template.faces[
    np.asarray(emb["lmk_face_idx"]).reshape(-1).astype(int)
]

weights = np.asarray(emb["lmk_b_coords"]).reshape(-1, 3)


def aperture(V):
    lm = np.einsum("tlvc,lv->tlc", V[:, triangles], weights)
    return (
        lm[:, [61, 62, 63], 1]
        - lm[:, [67, 66, 65], 1]
    ).mean(axis=1)


# Shared harmonic spatial mask
N = 5023
i, j = edges.T

A = sparse.coo_matrix(
    (
        np.ones(2 * len(edges)),
        (np.r_[i, j], np.r_[j, i])
    ),
    shape=(N, N)
).tocsr()

L = sparse.diags(np.asarray(A.sum(axis=1)).ravel()) - A

support = np.zeros(N, dtype=bool)
support[mouth] = True

for _ in range(3):
    support |= (A @ support.astype(float)) > 0

mask = np.zeros(N)
mask[mouth] = 1

free = np.setdiff1d(np.flatnonzero(support), mouth)

mask[free] = spsolve(
    L[free][:, free].tocsc(),
    -(L[free] @ mask)
)

mask = np.clip(mask, 0, 1)

a, b = edges[np.any(mask[edges] > 1e-10, axis=1)].T


def read_phones(path):
    text = path.read_text(encoding="utf-8")
    tiers = re.split(r"(?m)^\s*item\s+\[\d+\]:\s*$", text)

    for tier in tiers:
        name = re.search(r'name\s*=\s*"([^"]+)"', tier)

        if name and name.group(1).endswith("phones"):
            matches = re.findall(
                r'intervals\s+\[\d+\]:\s*'
                r'xmin\s*=\s*([\d.]+)\s*'
                r'xmax\s*=\s*([\d.]+)\s*'
                r'text\s*=\s*"([^"]*)"',
                tier
            )
            return [(float(s), float(e), p) for s,e,p in matches]

    return []


def smoothstep(u):
    return 3*u*u - 2*u*u*u


def edge_lengths(V):
    return np.linalg.norm(V[:, a] - V[:, b], axis=-1)


stats = Counter()
records = []

for item in manifest:

    name = item["clip"]

    if name not in grids:
        stats["missing_alignment"] += 1
        continue

    if abs(item["estimated_fps"] - 60) > 0.5:
        stats["fps_mismatch"] += 1
        continue

    V = np.load(
        ROOT / "meshes60" / f"{name}.npy"
    ).reshape(-1, N, 3)

    g = aperture(V)
    time = np.arange(len(V)) / 60
    frames = np.arange(len(V))

    targets = [
        (s,e,p) for s,e,p in read_phones(grids[name])
        if p.startswith(("m", "p", "b"))
    ]

    targets.sort(
        key=lambda x: (not x[2].startswith("m"), x[0])
    )

    if not targets:
        stats["no_bilabial"] += 1
        continue

    natural = edge_lengths(V)
    lo = natural.min(axis=0)
    hi = natural.max(axis=0)

    accepted = False

    for s, e, phone in targets:

        search = np.flatnonzero(
            (time >= s-0.1) & (time <= e+0.03)
        )

        if not len(search):
            continue

        peak = search[np.argmin(g[search])]

        if g[peak] > 0.001:
            continue

        before = np.flatnonzero(
            (frames < peak)
            & (frames >= peak-10)
            & (g >= 0.004)
        )

        after = np.flatnonzero(
            (frames > peak)
            & (frames <= peak+10)
            & (g >= 0.004)
        )

        if not len(before) or not len(after):
            continue

        start = int(before[-1])
        end = int(after[0])

        segment = V[start:end+1]
        D = np.zeros_like(segment)

        for t in range(start, end+1):

            u = (t-start)/(end-start)
            bridge = (1-u)*V[start] + u*V[end]

            if t <= peak:
                w = smoothstep((t-start)/(peak-start))
            else:
                w = smoothstep((end-t)/(end-peak))

            D[t-start] = w*mask[:,None]*(bridge-V[t])

        for scale in [1.0, 0.75, 0.5, 0.25]:

            candidate = segment + scale*D
            modified_gap = aperture(candidate)

            if modified_gap[peak-start] < 0.002:
                continue

            lengths = edge_lengths(candidate)

            excess = np.maximum.reduce([
                lengths / np.maximum(hi, 1e-6),
                lo / np.maximum(lengths, 1e-6),
                np.ones_like(lengths)
            ])

            p95 = np.percentile(excess, 95)
            maximum = excess.max()

            if p95 > 1.1 or maximum > 1.5:
                continue

            Vn = V.copy()
            Vn[start:end+1] = candidate

            for label, seq in [
                ("ground_truth", V),
                ("closure", Vn)
            ]:
                dst = ROOT / "cases" / label
                dst.mkdir(parents=True, exist_ok=True)
                np.save(
                    dst / f"{name}.npy",
                    seq[::2].reshape(-1,15069)
                )

            wavdir = ROOT / "wav"
            wavdir.mkdir(exist_ok=True)

            shutil.copyfile(
                ROOT / "corpus" / item["subject"]
                / f"{name}.wav",
                wavdir / f"{name}.wav"
            )

            records.append({
                "clip": name,
                "subject": item["subject"],
                "phoneme": phone,
                "start_frame60": start,
                "peak_frame60": int(peak),
                "end_frame60": end,
                "scale": scale,
                "original_gap": float(g[peak]),
                "modified_gap": float(modified_gap[peak-start]),
                "p95_excess": float(p95),
                "max_excess": float(maximum)
            })

            stats["accepted"] += 1

            print("Accepted:", name, phone)
            accepted = True
            break

        if accepted:
            break

    if not accepted:
        stats["no_valid_intervention"] += 1

(ROOT / "counterfactual_manifest.json").write_text(
    json.dumps(records, indent=2)
)

print("\nGeneration summary:", dict(stats))
