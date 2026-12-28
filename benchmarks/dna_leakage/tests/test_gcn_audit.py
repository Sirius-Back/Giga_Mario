import unittest

import numpy as np

from gcn_audit import stats


class Ranking(unittest.TestCase):
    def test_tied_rank(self):
        r = stats(np.ones((4,4)),np.array([1,1,2,2]))
        self.assertEqual(r["median_rank"],2)
        self.assertEqual(r["top1"],0)

    def test_recovery(self):
        f = np.array([0,1,0,1])
        r = stats((f[:,None]==f[None,:]).astype(float),f)
        self.assertEqual(r["recovery"],1)
