"""Run from the GeoSync release root. Keep all generated CSVs private."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
from statistics import fmean
import subprocess
import sys
import tempfile

CONDITIONS = {"ground_truth": "gt", "closure": "closure", "control": "control"}


def require(ok, reason):
    if not ok:
        raise SystemExit(reason)


def read(path, field):
    result = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["clip"], int(row[field]))
            require(key not in result, "Duplicate window")
            result[key] = row
    return result


def compare(paths):
    ref = read(Path("evidence/mesh.csv"), "start")
    require(len(ref) == 4298, "Unexpected archived window count")
    actual = {}
    names = None
    for condition, column in CONDITIONS.items():
        raw = read(paths[condition], "window_start")
        ids = sorted({name for name, _ in raw})
        require(len(ids) == 35 and (names is None or names == ids), "Clip set mismatch")
        names = ids
        codes = {name: f"C{i:02d}" for i, name in enumerate(ids, 1)}
        scores = {(codes[name], k): float(r["score"]) for (name, k), r in raw.items()}
        require(scores.keys() == ref.keys(), "Window keys differ from archive")
        errors = [abs(scores[k] - float(ref[k][column])) for k in ref]
        require(all(map(math.isfinite, errors)), "Non-finite comparison")
        print(condition, len(errors), "windows, maximum absolute error", max(errors))
        require(max(errors) <= 1e-4, "Score mismatch above 1e-4. Check model and settings.")
        actual[column] = scores

    for strict in (False, True):
        wins, flips = [], []
        for name in sorted({k[0] for k in ref}):
            if strict and int(ref[name, 0]["strict"]) != 1:
                continue
            keys = sorted(k for k in ref if k[0] == name)
            def signs(drops):
                stop = len(drops) // 5 * 5
                means = [fmean(drops[i:stop:5]) for i in range(5)]
                return fmean(drops) > 0, min(means) < 0 < max(means)
            result = signs([actual["gt"][k] - actual["closure"][k] for k in keys])
            expected = signs([float(ref[k]["gt"]) - float(ref[k]["closure"]) for k in keys])
            require(result == expected, f"Preference or reversal changed in {name}")
            if result[0]:
                wins.append(name)
            if result[1]:
                flips.append(name)
        print("Strict" if strict else "Accepted", "dense wins", len(wins),
              "reversals", len(flips), *flips)
    print("PASS: 12,894 scores within tolerance and all pair classifications agree.")


def depth(text, flag):
    pairs = dict(re.findall(r"(?m)^\s*(?:export\s+)?(\w+)=['\"]?(\d+)\b", text))
    match = re.search(r"--" + flag + r"(?:=|\s+)['\"]?(?:\$\{?)?(\w+)", text)
    value = match.group(1) if match else ""
    value = pairs.get(value, value)
    require(value.isdigit(), f"Cannot infer --{flag}. Inspect evaluation/scripts/plrs.sh")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    ev = root / "evaluation"
    batch = root / "geosync_batch"
    adapter = Path("experiments/rewards/evaluate_PLRS_dense.py").resolve()
    checkpoint = root / "checkpoints/model_eval.pth"
    launch = ev / "scripts/plrs.sh"
    for path in (adapter, launch, checkpoint, ev / "evaluate_PLRS.py"):
        require(path.is_file(), f"Missing {path.name}")
    text = "\n".join(line.split("#")[0] for line in launch.read_text().splitlines())
    flags = [item for flag in ("depth", "depth_audio") for item in ("--"+flag, depth(text, flag))]
    print("Using", *flags, flush=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ev), str(root)]))
    Path("build").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="plrs-", dir="build")).resolve()
    print("Private output", out.name, flush=True)
    paths = {}
    for condition in CONDITIONS:
        folder = batch / "cases" / condition
        meshes = list(folder.glob("*.npy"))
        require(len(meshes) == 35, f"Expected 35 {condition} meshes, found {len(meshes)}")
        require(all((batch / "wav" / (p.stem+".wav")).is_file() for p in meshes), "Missing audio")
        paths[condition] = out / (condition + ".csv")
        print("Scoring", condition, flush=True)
        cmd = [sys.executable, str(adapter), *flags, "--device", "cpu", "--stride", "1",
               "--model_path", str(checkpoint), "--wav_path", str(batch/"wav"),
               "--eval_data_path", str(folder), "--scores_csv", str(paths[condition])]
        with (out / (condition+".log")).open("w") as log:
            run = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        require(run.returncode == 0, f"Inspect build/{out.name}/{condition}.log")
    compare(paths)


if __name__ == "__main__":
    main()
