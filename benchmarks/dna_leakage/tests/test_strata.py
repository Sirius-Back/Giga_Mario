import unittest

import numpy as np
from external_strata import contrast


class WithinQuery(unittest.TestCase):
    def test_composition(self):
        kin=np.asarray([[0,1,1],[0,0,1],[0,0,0]],bool)
        z=np.array([.1,.2,.3])
        loss=z[None,:]+.02*(~kin)+np.arange(3)[:,None]*.1
        q=contrast(loss,kin,z,120)
        self.assertEqual(q["crossover"],2)
        for k in ("adjusted","adj_lo","adj_hi"):
            self.assertAlmostEqual(q[k],.02)
        with self.assertRaises(ValueError):
            contrast(loss,kin*False,z,20)
