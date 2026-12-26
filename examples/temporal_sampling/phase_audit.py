"""Analyze paired scores for one clip. Higher scores must mean better."""
import argparse
import csv
import json
import math
from statistics import fmean


def audit(original, edited, stride=5, margin=0.0):
    if len(original) != len(edited) or stride < 1 or len(original) < stride:
        raise ValueError("Need equal traces and at least one start per phase")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Use a finite, nonnegative margin")
    drops = [x-y for x, y in zip(original, edited)]
    if not all(map(math.isfinite, drops)):
        raise ValueError("Nonfinite score difference")
    stop = len(drops) // stride * stride
    phases = [fmean(drops[p:stop:stride]) for p in range(stride)]
    return dict(starts=len(drops), dense=fmean(drops), balanced_dense=fmean(drops[:stop]),
                discarded_tail=len(drops)-stop, stride=stride, phase_means=phases,
                margin=margin, reversal=min(phases) < -margin and max(phases) > margin)


def read_scores(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["start"]) for r in rows] != list(range(len(rows))):
        raise ValueError("Starts must be consecutive and begin at zero")
    return tuple([float(r[k]) for r in rows] for k in ("original", "edited"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--margin", type=float, default=0)
    args = parser.parse_args()
    print(json.dumps(audit(*read_scores(args.csv), args.stride, args.margin), indent=2))
