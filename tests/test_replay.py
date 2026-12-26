import unittest
from unittest.mock import patch

import replay
from paired import compare


class AuditTests(unittest.TestCase):
    def test_balance_discards_tail(self):
        self.assertEqual(replay.phase_means(list(range(10)) + [999]), [2.5,3.5,4.5,5.5,6.5])

    def test_strict(self):
        strict = [r for r in replay.mesh() if r["strict"]]
        self.assertEqual((len(strict), sum(r["reversal"] for r in strict)), (20, 5))
        self.assertTrue(all(r["dense"] > 0 for r in strict))

    def test_rgb(self):
        report = replay.rgb()
        self.assertEqual((report["affected"], report["n"]), (6,117))
        self.assertAlmostEqual(report["local"], 19.5 * report["global_drop"])

    def test_budget_mismatch(self):
        rows = replay.read("latent.csv")
        rows[0]["latent_norm"] = "0"
        with patch.object(replay, "read", return_value=rows):
            with self.assertRaisesRegex(ValueError, "unequal"):
                replay.latent()

    def test_pairs(self):
        result = compare()
        self.assertEqual((result["wins"], result["losses"], result["ties"]), (11,6,3))
        self.assertAlmostEqual(result["mean_pp"], 2.8960945, places=5)
