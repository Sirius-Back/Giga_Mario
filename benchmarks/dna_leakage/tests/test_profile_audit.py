import unittest

import numpy as np

from profile_audit import partition


class ProfileTests(unittest.TestCase):
    def test_components(self):
        y = np.array([[2.,2.],[1.,-1.]])
        q = np.ones(2,bool)
        result = dict(partition(y,y*0,np.arange(2),q))
        np.testing.assert_allclose(result[0],[4,4,0])
        np.testing.assert_allclose(result[1],[1,0,1])
        with self.assertRaises(ValueError):
            list(partition(y,y*0,np.zeros(2),q))
