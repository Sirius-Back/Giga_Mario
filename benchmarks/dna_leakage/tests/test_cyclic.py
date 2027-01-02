import unittest

import numpy as np

from cyclic import circular


class Rotation(unittest.TestCase):
    def test_strands_and_origins(self):
        x = np.array([[0,1,1,2,2],[2,0,1,1,2],[1,1,2,2,3],[0,0,0,0,0]])
        dev = np.array([2,0,1])
        direct, both = circular(x, dev)
        self.assertEqual(direct[0,2],5)
        self.assertLess(direct[0,0],5)
        self.assertEqual(both[0,1],5)
        self.assertEqual(direct[3,1],1)
        alt = x.copy()
        alt[2] = np.roll(x[2],3)
        for a,b in zip(circular(alt,dev),(direct,both)):
            np.testing.assert_array_equal(a,b)
