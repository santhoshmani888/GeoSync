import unittest
from margins import reversals
from replay import mesh


class MarginTests(unittest.TestCase):
    def test_strict_sweep(self):
        strict = [r for r in mesh() if r["strict"]]
        self.assertEqual([reversals(strict, m) for m in (0, .001, .005)], [5, 3, 2])
