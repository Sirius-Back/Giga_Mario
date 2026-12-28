import unittest

import numpy as np

from tissue_features import features


class Symmetry(unittest.TestCase):
    def test_strands(self):
        x=features(["AAACGCTT","AAGCGTTT"],[np.arange(12).reshape(3,4)])
        np.testing.assert_array_equal(x[0],x[1])
