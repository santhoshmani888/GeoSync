import json
import pickle
import re
import zipfile
import numpy as np

from pathlib import Path
from scipy.io import wavfile

root = Path("data/trainingdata")
out = Path("geosync_batch")

rng = np.random.default_rng(2026)

V = np.load(
    root / "data_verts.npy",
    mmap_mode="r"
)

with open(root / "subj_seq_to_idx.pkl", "rb") as f:
    mapping = pickle.load(f, encoding="latin1")

with open(root / "raw_audio_fixed.pkl", "rb") as f:
    audio = pickle.load(f, encoding="latin1")

transcripts = zipfile.ZipFile(
    "data/sentencestext.zip"
)

manifest = []

for subject in sorted(mapping):

    text = transcripts.read(
        f"{subject}.txt"
    ).decode("utf-8-sig", errors="replace")

    sentences = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    available = []

    for seq in sorted(mapping[subject]):

        match = re.fullmatch(r"sentence(\d+)", seq)

        if not match:
            continue

        number = int(match.group(1))

        if (
            1 <= number <= len(sentences)
            and seq in audio[subject]
        ):
            available.append(seq)

    selected = rng.choice(
        available,
        size=min(4, len(available)),
        replace=False
    )

    for seq in selected:

        name = f"{subject}_{seq}"

        number = int(seq.replace("sentence", ""))

        sentence = sentences[number - 1]

        # Extract chronologically ordered vertex frames
        frame_map = mapping[subject][seq]

        indices = [
            frame_map[k]
            for k in sorted(frame_map, key=int)
        ]

        mesh = np.asarray(
            V[indices]
        ).reshape(-1, 15069)

        entry = audio[subject][seq]

        waveform = np.asarray(entry["audio"])

        sr = int(entry["sample_rate"])

        # MFA corpus organized by speaker
        corpus = out / "corpus" / subject
        corpus.mkdir(parents=True, exist_ok=True)

        mesh_dir = out / "meshes60"
        mesh_dir.mkdir(parents=True, exist_ok=True)

        wavfile.write(
            corpus / f"{name}.wav",
            sr,
            waveform
        )

        (corpus / f"{name}.lab").write_text(
            sentence + "\n",
            encoding="utf-8"
        )

        np.save(
            mesh_dir / f"{name}.npy",
            mesh
        )

        fps_est = len(mesh) / (len(waveform) / sr)

        manifest.append({
            "clip": name,
            "subject": subject,
            "sequence": seq,
            "transcript": sentence,
            "frames": len(mesh),
            "estimated_fps": fps_est
        })

        print(name, len(mesh), round(fps_est, 3))

with open(out / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

print("Total sequences:", len(manifest))