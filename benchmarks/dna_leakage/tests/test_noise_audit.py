import unittest

import numpy as np

from noise_audit import parts


class Components(unittest.TestCase):
    def test_exact(self):
        y=np.array([-1.,1.])
        self.assertEqual(parts(y,y+1),dict(spread=1.,bias=1.,association=-2.))
        self.assertEqual(parts(y,-y),dict(spread=1.,bias=0.,association=2.))
