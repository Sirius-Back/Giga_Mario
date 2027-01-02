import unittest

import numpy as np

from validation_choice import weight


class ResidualWeight(unittest.TestCase):
    def test_bounds(self):
        a=np.arange(5.)
        for slope,expected in [(-1,0),(.5,.5),(2,1)]:
            self.assertAlmostEqual(weight(a,slope*a),expected)
        self.assertEqual(weight(a*0,a),0)
