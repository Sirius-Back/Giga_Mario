import unittest

import numpy as np

from profile_check import divergence


class Shape(unittest.TestCase):
    def test_scale_and_broadcast(self):
        y=np.array([[0.,2.],[10.,0.]])
        p=np.array([[1.,0.]])
        np.testing.assert_allclose(divergence(y,p),[np.log(2),0],atol=1e-9)
