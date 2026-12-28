import unittest

import numpy as np
from external_swap import pair


class Replacement(unittest.TestCase):
    def test_only_one_changed(self):
        gc=np.arange(601)
        gc[-1]=312
        x,y=pair(list(range(600)),600,gc,42)
        self.assertEqual(len(set(x)&set(y)),549)
        self.assertEqual((x[-1],y[-1]),(312,600))
        np.testing.assert_array_equal(x[:-1],y[:-1])
        with self.assertRaises(ValueError):
            pair(list(range(601)),600,gc,42)
