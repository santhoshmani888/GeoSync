"""Paired full-budget donor comparison with speaker-cluster resampling."""
import random
from collections import defaultdict
from statistics import fmean

from replay import latent, read


def compare():
    latent()  # validate matched budgets and unique keys first
    by_clip = defaultdict(dict)
    for row in read("latent.csv"):
        if row["family"] == "donor" and float(row["fraction"]) == 1:
            by_clip[row["clip"]][row["method"]] = float(row["recovery"])
    clusters = defaultdict(list)
    for row in read("latent.csv"):
        if row["method"] == "decoder_aware" and float(row["fraction"]) == 1:
            scores = by_clip[row["clip"]]
            clusters[row["speaker"]].append(
                100 * (scores["decoder_aware"] - scores["coordinate_pooling"]))
    rng = random.Random(42)
    groups = list(clusters.values())
    values = sum(groups, [])
    boot = sorted(fmean(sum(rng.choices(groups, k=len(groups)), []))
                  for _ in range(10000))
    return dict(clips=len(values), speakers=len(groups), mean_pp=fmean(values),
                wins=sum(d > 0 for d in values), losses=sum(d < 0 for d in values),
                ties=values.count(0), interval_pp=(boot[249], boot[9749]))


if __name__ == "__main__":
    print(compare())
