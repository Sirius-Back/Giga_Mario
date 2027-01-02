import unittest
import numpy as np
from external_calibration import affine,decomposition,support


class Calibration(unittest.TestCase):
    def test_ties_and_reversal(self):
        y=np.array([0.,1.,0.,1.])
        for p,m,d in [(y,0,.25),(1-y,.75,0),(y*0+.5,0,0)]:
            np.testing.assert_allclose(decomposition(y,p),[m,d,.25])
        a,b=affine(y[:,None],y[:,None])
        np.testing.assert_allclose([a,b],[[0],[1]])

    def test_support(self):
        rows=[{"block":i} for i in range(84)]
        self.assertEqual(len(set(support(rows,np.arange(80),[81],156700))),64)
        rows[81]["block"]=0
        with self.assertRaises(ValueError):
            support(rows,np.arange(80),[81],156700)
