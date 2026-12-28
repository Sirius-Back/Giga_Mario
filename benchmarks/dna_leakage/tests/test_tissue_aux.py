import unittest

import numpy as np

from tissue_aux import shuffle


class Auxiliary(unittest.TestCase):
    def test_isolation(self):
        y=np.arange(80).reshape(10,8)
        m=shuffle(y,np.arange(7),"ctcf",42)
        np.testing.assert_array_equal(y[7:],m[7:])
        np.testing.assert_array_equal(y[:,4:],m[:,4:])
        self.assertFalse(np.array_equal(y,m))
        self.assertEqual(sorted(map(tuple,y[:7,:4])),sorted(map(tuple,m[:7,:4])))
