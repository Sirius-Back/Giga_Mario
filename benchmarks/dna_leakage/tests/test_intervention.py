import unittest

import numpy as np
from intervention import matched_controls


class Removal(unittest.TestCase):
    def test_equal_species_min_distance(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("scipy required")
        g=np.array([.5,.4,.4,.55,.42,.71])
        sp=np.array(["a","b","a","a","b","b"])
        rng=np.random.default_rng(42)
        m=matched_controls(np.arange(2),np.arange(2,6),sp,g,rng)
        np.testing.assert_array_equal(m,[[0,3],[1,4]])
        with self.assertRaises(ValueError):
            matched_controls(np.arange(2),np.array([2]),sp,g,rng)
