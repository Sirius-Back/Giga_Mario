import unittest

import numpy as np

from external_fit import gate,report,ROLES,transform


class Skill(unittest.TestCase):
    def test_require_generalization(self):
        y=np.tile([[0.],[1.]],(5,4))
        q={k:[i*2,i*2+1] for i,k in enumerate(ROLES)}
        p=y.copy()
        rec=report(y,p,np.full(4,.5),q)
        self.assertTrue(gate(rec))
        p[q["test"]]=.5
        rec=report(y,p,np.full(4,.5),q)
        self.assertFalse(gate(rec))
        self.assertEqual(rec["test_auc"],.5)
        rec["test"]=0.
        self.assertFalse(gate(rec))

    def test_untouched_scaler(self):
        x=np.arange(20.).reshape(5,4)
        a=transform(x,[0,1],False)
        x[3:]+=100
        np.testing.assert_array_equal(a[:2],transform(x,[0,1],False)[:2])
