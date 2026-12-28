import unittest

import numpy as np

from coding_qc import check


class QC(unittest.TestCase):
    def test_intercept_never_uses_validation(self):
        y = np.array([[1, 0], [1, 1], [0, 0]])
        out = check(y, np.ones_like(y), np.array([.25, 1., .75]), np.array(["train", "val", "zsv"]))
        self.assertEqual(out["null_mse"], .25)
        self.assertEqual((out["recall0"], out["recall1"]), (0, 1))

    def test_missing_support(self):
        y = np.ones((2, 4))
        with self.assertRaises(ValueError):
            check(y, y, np.zeros(2), np.array(["train", "zsv"]))
