import unittest

import numpy as np

from gc_diagnosis import diagnose


class Skill(unittest.TestCase):
    def test_inversion(self):
        y=np.array([0.,1.,1.,0.])
        x=np.array([0.,1.,0.,1.])
        a=np.arange(4)<2
        q=diagnose(y,x,a,~a,dict(null_mse=.25,gc3_ols_train=0,gc3_ridge_train=0,
                                  gc3_ridge_zsv=1,gc3_ols_zsv=1))
        self.assertEqual(q["train_skill"],1)
        self.assertEqual(q["ridge_skill"],0)
        self.assertLess(q["r_z"],0)
