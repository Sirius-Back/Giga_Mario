import unittest

import numpy as np

from mpra_scale import extra


class Quarantine(unittest.TestCase):
    def test_components(self):
        group=np.r_[np.repeat(0,26),np.repeat(np.arange(1,12),2)]
        ids=extra(group,{2},2)
        self.assertEqual(ids.shape,(5,2))
        self.assertEqual(set(group[ids].flatten()),set(range(1,12))-{2})
        with self.assertRaises(ValueError):
            extra(group,{2,3},2)
