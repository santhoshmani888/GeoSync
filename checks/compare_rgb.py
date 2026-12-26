"""Compare a private pilot rerun with the published numerical evidence."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

out = Path(sys.argv[1])
report = json.loads((out / "summary.json").read_text())
np.testing.assert_equal([report[k] for k in ("best_shift", "clean_region_offset")], [3, 3])
for key in ("bilabial", "sham", "nonbilabial"):
    item = report["conditions"][key]
    np.testing.assert_equal(item["changed_frames"], [9, 10] if key == "nonbilabial" else [98, 99])
    by_ms = {r["audio_shift_ms"]: r for r in item["results"]}
    with open("evidence/reported_offsets.csv") as f:
        for row in csv.DictReader(f):
            actual = by_ms[int(row["shift_ms"])]
            np.testing.assert_equal(actual["affected_windows"], 6)
            np.testing.assert_allclose(actual["mean_local_drop"], float(row[key]), atol=1e-4)
            np.testing.assert_allclose(actual["max_outside_abs_drop"], 0, atol=1e-5)
read = lambda p: np.loadtxt(p, delimiter=",", skiprows=1)
np.testing.assert_allclose(read(out / "bilabial_3.csv"), read("evidence/rgb.csv"), atol=1e-4)
print("Pilot trace and 12 offset means agree within tolerance.")
