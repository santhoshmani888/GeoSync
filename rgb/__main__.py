"""Run from the release root with python -m rgb."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .scoring import calibrate, score, window_count


def frames(folder, expected=None):
    from PIL import Image
    paths = sorted(folder.glob("*.png"))
    names = [p.name for p in paths]
    if not names or (expected is not None and names != expected):
        raise ValueError(f"Missing or mismatched PNG names in {folder}")
    images = []
    for path in paths:
        with Image.open(path) as im:
            if im.size != (224, 224):
                raise ValueError(f"Expected a 224 square crop at {path}")
            images.append(np.asarray(im.convert("RGB"))[..., ::-1])
    return np.stack(images), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Private project root")
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--shifts", type=int, nargs="+", default=[0, 2, 3, 4])
    parser.add_argument("--bilabial-only", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or args.out.exists():
        parser.error("Choose a positive batch size and a fresh output path")
    import torch
    from scipy.io import wavfile
    from python_speech_features import mfcc

    repo = args.root / "third_party/syncnet_python"
    sys.path.insert(0, str(repo.resolve()))
    from SyncNetModel import S
    model = S()
    state = torch.load(repo / "data/syncnet_v2_modern.pt",
                       map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(args.device).eval().requires_grad_(False)
    folder = args.root / "rgb_sync_inputs"
    gt, names = frames(folder / "gt")
    sr, wav = wavfile.read(args.root / "audios/test_audio.wav")
    if sr != 16000 or wav.ndim != 1 or wav.dtype != np.int16:
        raise ValueError("Expected mono 16 kHz PCM16")
    features = mfcc(wav, sr).astype(np.float32)
    n = window_count(len(gt), len(wav), len(features))
    if n <= 30:
        raise ValueError("Need more than 30 dense windows")

    @torch.inference_mode()
    def embed(forward, sample):
        outputs = []
        for start in range(0, n, args.batch):
            batch = np.stack([sample(i) for i in range(start, min(start+args.batch, n))])
            outputs.append(forward(torch.from_numpy(batch).float().to(args.device)).cpu().numpy())
        result = np.concatenate(outputs)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite embeddings")
        return result

    def visual(x):
        return embed(model.forward_lip, lambda i: x[i:i+5].transpose(3, 0, 1, 2))

    original = visual(gt)
    audio = embed(model.forward_aud, lambda i: features[4*i:4*i+20].T[None])
    best, costs = calibrate(original, audio)
    report = dict(video_frames=len(gt), dense_windows=n, best_shift=best,
                  original_costs=costs, conditions={})
    variants = {"bilabial": "cf"}
    if not args.bilabial_only:
        variants.update(sham="sham_blur", nonbilabial="nonbilabial")
    traces = {}
    for name, subdir in variants.items():
        x, _ = frames(folder / subdir, names)
        edits = np.flatnonzero(np.any(gt != x, axis=(1, 2, 3))).tolist()
        if name == "bilabial":
            clean, _ = calibrate(original, audio, edits)
            report["clean_region_offset"] = clean
            shifts = sorted(set(args.shifts) | {best, clean, max(-15, clean-1), min(15, clean+1)})
        changed = visual(x)
        rows = []
        for shift in shifts:
            metrics, trace = score(original, changed, audio, edits, shift)
            rows.append(metrics)
            traces[f"{name}_{shift}.csv"] = list(trace)
        report["conditions"][name] = dict(changed_frames=edits, results=rows)
    args.out.mkdir(parents=True)
    for filename, trace in traces.items():
        with (args.out / filename).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow("window_start time_start reward_gt reward_cf reward_drop affected".split())
            writer.writerows(trace)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Original and clean shifts", best, clean, "frames. Saved", args.out)


if __name__ == "__main__":
    main()
