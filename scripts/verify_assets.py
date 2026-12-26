"""Read-only inventory. Never loads checkpoints, pickle files or upstream code."""
import argparse
from pathlib import Path
import sys
import wave

FILES = {
    "mesh": ["data/trainingdata/data_verts.npy", "data/trainingdata/subj_seq_to_idx.pkl",
             "data/trainingdata/raw_audio_fixed.pkl", "data/sentencestext.zip",
             "assets/flame_template.ply", "assets/flame_static_embedding_68.pkl",
             "mesh_edges.npy", "mouth_indices.npy"],
    "reward": ["evaluation/evaluate_PLRS.py", "checkpoints/model_eval.pth"],
    "latent": ["mesh_faces.npy", "mouth_indices.npy", "geosync_batch/closure_audit.json",
               "geosync_batch/counterfactual_manifest.json", "checkpoints/ltx2_vae/vae/config.json"],
    "rgb": ["third_party/syncnet_python/SyncNetModel.py",
            "third_party/syncnet_python/data/syncnet_v2_modern.pt", "audios/test_audio.wav"],
}
GROUPS = {
    "latent": ["geosync_batch/cases/ground_truth/*.npy", "geosync_batch/cases/closure/*.npy",
               "checkpoints/ltx2_vae/vae/*.safetensors"],
    "reward": ["geosync_batch/wav/*.wav"] +
              [f"geosync_batch/cases/{case}/*.npy" for case in ("ground_truth", "closure", "control")],
}


def problems(root, experiment):
    for name in FILES[experiment]:
        p = root / name
        if not p.is_file() or not p.stat().st_size:
            yield f"Missing or empty {name}"
    for pattern in GROUPS.get(experiment, []):
        if not any(p.is_file() and p.stat().st_size for p in root.glob(pattern)):
            yield f"No nonempty file matching {pattern}"
    if experiment != "rgb":
        return
    try:
        with wave.open(str(root / "audios/test_audio.wav"), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                yield "Expected mono PCM16 at 16 kHz"
            if wav.getnframes() < 36 * 640:
                yield "WAV too short for calibration"
    except (OSError, EOFError, wave.Error):
        yield "Cannot read WAV header"
    reference = None
    for track in ("gt", "cf", "sham_blur", "nonbilabial"):
        paths = sorted((root / "rgb_sync_inputs" / track).glob("*.png"))
        names = [p.name for p in paths]
        if len(paths) < 36:
            yield f"{track} needs at least 36 frames, found {len(paths)}"
        if reference is None:
            reference = names
        elif names != reference:
            yield f"{track} filenames differ from gt"
        for p in paths:
            with p.open("rb") as stream:
                header = stream.read(24)
            if header[:8] != b"\x89PNG\r\n\x1a\n" or header[16:24] != (224).to_bytes(4, "big") * 2:
                yield f"{track} has a non-PNG or unexpected dimensions"
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--experiment", choices=FILES, required=True)
    args = parser.parse_args()
    errors = list(problems(args.root.expanduser(), args.experiment))
    for error in errors:
        print("FAIL", error)
    if not errors:
        print("OK", args.experiment, "inventory only")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
