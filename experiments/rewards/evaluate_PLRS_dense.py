import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

import evaluate_PLRS as base


# Parse the additional diagnostic arguments
parser = argparse.ArgumentParser(add_help=False)

parser.add_argument("--stride", type=int, default=1)
parser.add_argument("--scores_csv", required=True)
parser.add_argument("--batch_size", type=int, default=32)

local_args, remaining = parser.parse_known_args()

sys.argv = [sys.argv[0]] + remaining

assert local_args.stride > 0
assert local_args.batch_size > 0


@torch.no_grad()
def compute_dense(model, eval_data_path, wav_path):

    model.eval()

    device = next(model.parameters()).device

    rows = []
    clip_means = []

    for path in sorted(Path(eval_data_path).glob("*.npy")):

        V = np.load(path)

        if "vertices_npy" in eval_data_path:
            V = V[::2]

        audio_path = Path(wav_path) / (
            path.stem + ".wav"
        )

        audios = base.load_audio_mel(str(audio_path))

        clip_num = min(
            len(audios),
            V.shape[0] - 4
        )

        # Exactly reproduce the original stride-5 case
        if local_args.stride == 5:
            starts = list(range(
                0, (clip_num // 5) * 5, 5
            ))
        else:
            starts = list(range(
                0, clip_num, local_args.stride
            ))

        assert starts, "No valid windows"

        scores = []

        for k in range(
            0, len(starts), local_args.batch_size
        ):

            batch = starts[
                k:k + local_args.batch_size
            ]

            vb = torch.stack([
                torch.from_numpy(V[i:i+5])
                for i in batch
            ]).float().to(device)

            ab = torch.stack([
                audios[i] for i in batch
            ]).unsqueeze(1).to(device)

            vf, af = model(vb, ab)

            # Preserve the authors' diagonal similarity
            s = (vf @ af.t()).diag().cpu().numpy()

            scores.extend(s.tolist())

        for i, score in zip(starts, scores):

            rows.append({
                "clip": path.stem,
                "window_start": i,
                "window_end_exclusive": i + 5,
                "start_s": i / 30,
                "center_s": (i + 2) / 30,
                "end_s": (i + 5) / 30,
                "score": float(score)
            })

        mean_score = np.mean(scores)

        print("Clip:", path.stem)
        print("Stride:", local_args.stride)
        print("Windows:", len(scores))
        print("Mean score:", mean_score)

        clip_means.append(mean_score)

    assert clip_means, "No mesh files evaluated"

    output = Path(local_args.scores_csv)
    output.parent.mkdir(exist_ok=True, parents=True)

    with output.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", output)

    return torch.tensor(np.mean(clip_means))


# Replace only the evaluation function.
# Retain the original model initialization.
base.compute_plrs = compute_dense

base.main(base.get_args())