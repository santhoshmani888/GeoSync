import json
import pickle
import numpy as np
import trimesh
from pathlib import Path
from collections import Counter

root = Path("geosync_batch")

template = trimesh.load(
    "assets/flame_template.ply",
    process=False
)

with open("assets/flame_static_embedding_68.pkl", "rb") as f:
    emb = pickle.load(f, encoding="latin1")

triangles = template.faces[
    np.asarray(emb["lmk_face_idx"]).reshape(-1).astype(int)
]

weights = np.asarray(emb["lmk_b_coords"]).reshape(68, 3)

def aperture(v):
    v = v.reshape(-1, 5023, 3)

    lm = np.einsum(
        "tlvc,lv->tlc",
        v[:, triangles],
        weights
    )

    return (
        lm[:, [61, 62, 63], 1]
        - lm[:, [67, 66, 65], 1]
    ).mean(axis=1)

manifest = json.loads(
    (root / "counterfactual_manifest.json").read_text()
)

stats = Counter()
data = []

for item in manifest:

    clip = item["clip"]

    gt = aperture(np.load(
        root / "cases/ground_truth" / f"{clip}.npy"
    ))

    neg = aperture(np.load(
        root / "cases/closure" / f"{clip}.npy"
    ))

    start = item["start_frame60"] // 2
    end = min(
        (item["end_frame60"] + 1) // 2,
        len(gt) - 1
    )

    original_min = gt[start:end + 1].min()
    modified_min = neg[start:end + 1].min()

    valid_closure = original_min <= 0.001
    removed = modified_min >= 0.002

    stats["total"] += 1
    stats["original_closure"] += int(valid_closure)
    stats["verified_removal"] += int(
        valid_closure and removed
    )

    data.append({
        "clip": clip,
        "phoneme": item["phoneme"],
        "original_min": float(original_min),
        "modified_min": float(modified_min),
        "closure_removed": bool(valid_closure and removed)
    })

    print(
        clip,
        item["phoneme"],
        "GT:", round(original_min * 1000, 3),
        "Modified:", round(modified_min * 1000, 3),
        "Removed:", valid_closure and removed
    )

(root / "closure_audit.json").write_text(
    json.dumps(data, indent=2)
)

print("\nSummary:", dict(stats))