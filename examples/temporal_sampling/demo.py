"""Construct a synthetic lip-closure example and compare three scoring rules."""
import csv
import json
from pathlib import Path
from statistics import fmean

from phase_audit import audit
from plot import draw

WEIGHTS = (1, 2, 4, 2, 1)


def signals():
    # 24 frames yield exactly 20 overlapping five-frame windows.
    aperture = [0.8] * 24
    aperture[8:15] = [.65, .4, 0., 0., .4, .65, .8]
    edit = aperture.copy()
    edit[10:12] = [.3, .3]
    # A one-frame delay in the proxy target misaligns the onset of closure.
    delayed = [aperture[0]] + aperture[:-1]
    return aperture, edit, delayed


def scores(track, target, weights):
    losses = [(a-b)**2 for a, b in zip(track, target)]
    return [-fmean(losses[k:k+len(weights)], weights=weights)
            for k in range(len(track)-len(weights)+1)]


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    original, edited, delayed = signals()
    reports = {}
    for name, target, weights in (("delayed", delayed, WEIGHTS),
                                  ("uniform", delayed, (1,)*5),
                                  ("aligned", original, WEIGHTS)):
        a, b = [scores(track, target, weights) for track in (original, edited)]
        reports[name] = audit(a, b)
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["start", "original", "edited"])
            writer.writerows((k, x, y) for k, (x, y) in enumerate(zip(a, b)))
    payload = dict(synthetic=True, weights=WEIGHTS, original=original,
                   edited=edited, delayed_target=delayed, results=reports)
    (out / "results.json").write_text(json.dumps(payload, indent=2)+"\n")
    draw(out / "comparison.svg", payload)
    return reports


if __name__ == "__main__":
    print("Synthetic example | positive differences favor the original")
    for label, result in run(Path("build")).items():
        print(f"{label:8}  dense {result['dense']:+.5f}  reversal {result['reversal']}")
    print("See build/comparison.svg and build/results.json")
