import unittest

import numpy as np
from external_extend import verify_overlap


class OverlapCheck(unittest.TestCase):
    def test_alignment(self):
        x=np.arange(12.).reshape(3,4)
        self.assertAlmostEqual(verify_overlap(x,x+1e-6),1e-6)
        with self.assertRaises(AssertionError):
            verify_overlap(x,x[::-1])
        with self.assertRaises(ValueError):
            verify_overlap(x,x[:2])
