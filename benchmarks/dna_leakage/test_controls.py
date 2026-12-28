import unittest
import numpy as np

from controls import macro_f1, run


class Controls(unittest.TestCase):
    def test_metric(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(macro_f1(y, 1-y, 2), 0)
        self.assertEqual(macro_f1(y, y, 2), 1)

    def test_determinism_and_controls(self):
        data = list(run(101, 64))
        self.assertEqual(data, list(run(101, 64)))
        self.assertEqual(len(data), 24)
        scores = {(r["task"], r["model"], r["arm"]): r["score"] for r in data}
        for arm in ("absent", "present"):
            self.assertEqual(scores["seq2seq_rc", "reversed_lookup", arm], 1)
            self.assertEqual(scores["seq2site_A", "lookup", arm], 1)
            self.assertAlmostEqual(scores["seq2expression_gc", "gc_ols", arm], 0)
        self.assertEqual(scores["seq2site_family", "1nn", "present"], 1)
        self.assertLess(scores["seq2site_family", "1nn", "absent"], .6)
        self.assertGreater(scores["seq2expression_family", "1nn", "absent"], .5)
        self.assertEqual(scores["seq2expression_family", "1nn", "present"], 0)
