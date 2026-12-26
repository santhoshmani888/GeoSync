from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from demo import run, signals
from phase_audit import audit, read_scores


class AuditTests(unittest.TestCase):
    def test_only_two_frames_change(self):
        x, y, _ = signals()
        self.assertEqual([k for k in range(len(x)) if x[k]!=y[k]], [10, 11])

    def test_example_and_controls(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            result = run(out)
            self.assertEqual([r["reversal"] for r in result.values()], [True, False, False])
            self.assertAlmostEqual(result["delayed"]["dense"], -.003)
            self.assertAlmostEqual(result["aligned"]["dense"], .009)
            for d in result["uniform"]["phase_means"]:
                self.assertAlmostEqual(d, -.003)
            self.assertEqual(audit(*read_scores(out/"delayed.csv")), result["delayed"])
            ET.parse(out/"comparison.svg")

    def test_margin(self):
        self.assertFalse(audit([1, -1], [0, 0], 2, 1)["reversal"])

    def test_tail(self):
        r = audit([1, -1, 3], [0]*3, 2)
        self.assertEqual((r["dense"], r["balanced_dense"], r["discarded_tail"]), (1, 0, 1))

    def test_bad_values(self):
        for x in ([0], [0, float("nan")], [0, float("inf")]):
            with self.assertRaises(ValueError):
                audit(x, [0, 0], 2)

    def test_missing_start(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"bad.csv"
            p.write_text("start,original,edited\n0,1,2\n2,1,2\n")
            with self.assertRaises(ValueError):
                read_scores(p)
