import unittest

from zsv import integrity, metrics


class TestZsv(unittest.TestCase):
    def test_direction(self):
        self.assertAlmostEqual(metrics(1, .9, .8, .7)["gap"], .2)
        self.assertAlmostEqual(metrics(0, .1, .2, .4, loss=True)["test_gap"], .2)
        with self.assertRaises(ValueError):
            metrics(0, 0, 0, float("nan"))

    def test_holdout_against_every_role(self):
        seq = dict(enumerate(["AAAA", "CCCC", "AGTG", "ACAC"]))
        roles = dict(enumerate(["train", "val", "test", "zsv"]))
        families = {i:i for i in seq}
        self.assertEqual(integrity(seq, families, roles)["zsv_exact_rc"], 0)
        for i in range(3):
            with self.assertRaises(ValueError):
                integrity(seq, families | {3:i}, roles)
            with self.assertRaises(ValueError):
                integrity(seq | {3:seq[i]}, families, roles)
        with self.assertRaises(ValueError):
            integrity(seq | {3:"CACT"}, families, roles)
