"""Audit GeoSync's archived scores without loading any model or dataset."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

DATA = Path(__file__).resolve().parent / "evidence"


def read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def phase_means(drops):
    """Use exactly the same number of five-frame windows in each phase."""
    end = len(drops) - len(drops) % 5
    check(end > 0, "need at least five starts")
    return [fmean(drops[p:end:5]) for p in range(5)]


def mesh():
    groups = defaultdict(list)
    for row in read("mesh.csv"):
        groups[row["clip"]].append(row)
    output = []
    for clip, rows in sorted(groups.items()):
        check([int(r["start"]) for r in rows] == list(range(len(rows))), clip)
        drops = [float(r["gt"]) - float(r["closure"]) for r in rows]
        phases = phase_means(drops)
        check(all(d == 0 for d, r in zip(drops, rows) if r["edited"] == "0"),
              "unexpected change outside edit")
        output.append(dict(clip=clip, speaker=rows[0]["speaker"],
                           strict=int(rows[0]["strict"]), dense=fmean(drops),
                           reversal=int(min(phases) < 0 < max(phases)),
                           **{f"phase{i}": v for i, v in enumerate(phases)}))
    return output


def latent():
    groups = defaultdict(dict)
    for row in read("latent.csv"):
        key = row["family"], row["fraction"], row["method"]
        check(row["clip"] not in groups[key], "duplicate latent row")
        groups[key][row["clip"]] = row
        expected = 1 - float(row["local_error"]) / float(row["initial_error"])
        check(math.isclose(expected, float(row["recovery"]), abs_tol=1e-6), "recovery")
    summary = []
    for (family, fraction, method), cases in sorted(groups.items()):
        baseline = groups[family, fraction, "coordinate_pooling"] if family == "donor" else None
        if baseline is not None:
            check(cases.keys() == baseline.keys(), "unpaired donor")
            for clip, row in cases.items():
                check(int(row["actual_support"]) == 4 and math.isclose(
                    float(row["latent_norm"]), float(baseline[clip]["budget"]),
                    abs_tol=1e-5), "unequal donor budget")
        summary.append(dict(family=family, fraction=fraction, method=method,
                            n=len(cases), speakers=len({r["speaker"] for r in cases.values()}),
                            **{k: fmean(float(r[k]) for r in cases.values())
                               for k in ("recovery", "outside_rmse", "actual_support", "latent_norm")}))
    return summary


def rgb():
    rows = read("rgb.csv")
    ref = json.loads((DATA / "rgb_summary.json").read_text())
    check([int(r["window_start"]) for r in rows] == list(range(ref["valid_windows"])),
          "unexpected RGB timeline")
    drops, local = [], []
    for k, row in enumerate(rows):
        affected = any(k <= t < k + 5 for t in ref["changed_frames"])
        d = float(row["reward_gt"]) - float(row["reward_cf"])
        check(affected == bool(int(row["affected"])) and d == float(row["reward_drop"]),
              "window mismatch")
        if affected:
            local.append(d)
        else:
            check(d == 0, "change outside RGB event")
        drops.append(d)
    for value, field in [(fmean(local), "mean_local_drop"), (fmean(drops), "mean_global_drop")]:
        check(math.isclose(value, ref[field], abs_tol=1e-6), field)
    return dict(n=len(rows), affected=len(local), local=fmean(local), global_drop=fmean(drops),
                phases=phase_means(drops))


def main():
    out = Path("build")
    out.mkdir(exist_ok=True)
    clips = mesh()
    for name, rows in [("mesh", clips), ("latent", latent())]:
        with (out / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    report = {"rgb": rgb()}
    for name, rows in [("accepted", clips), ("strict", [r for r in clips if r["strict"]])]:
        report[name] = dict(n=len(rows), wins=sum(r["dense"] > 0 for r in rows),
                            reversals=sum(r["reversal"] for r in rows))
    body = json.dumps(report, indent=2, allow_nan=False)
    (out / "report.json").write_text(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
