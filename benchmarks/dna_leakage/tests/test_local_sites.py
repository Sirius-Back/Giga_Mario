import unittest

import numpy as np

from local_sites import rescan, threshold


class LocalSites(unittest.TestCase):
    def test_tied_cutoff(self):
        self.assertAlmostEqual(threshold(np.array([1,0,1,0]),np.array([.8,.8,.6,.1])),.6)

    def test_interval(self):
        seq = np.array([[0,1,1,0,1],[1,1,1,1,1]])
        motif = np.eye(4)[:2]
        np.testing.assert_array_equal(rescan(seq,[motif]),[[1,1,0,1,1],[0,0,0,0,0]])
