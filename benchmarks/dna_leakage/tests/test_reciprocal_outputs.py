import unittest

import numpy as np
from reciprocal_outputs import evaluate, per_output
from external_fit import ROLES, report


class TissueMetrics(unittest.TestCase):
    def test_ties_and_unavailable_auc(self):
        y = np.array([[0,1,1,0],[1,1,0,1]])
        p = np.array([[.2,.3,.2,.3],[.2,.5,.5,.9]])
        stats = evaluate(y,p,y.mean(0))
        np.testing.assert_allclose(stats["auc"], [.5,np.nan,0.,1.])
        with self.assertRaises(ValueError):
            evaluate(y,p*2,y.mean(0))

    def test_aggregate_can_hide_failed_output(self):
        y = np.tile([[0,1,1,0],[1,0,0,1]],(10,1)).astype(float)
        p = y.copy()
        p[:,0] = .5
        q = {k:np.arange(4*j,4*j+4) for j,k in enumerate(ROLES)}
        rec = report(y,p,y.mean(0),q)
        rec.update(draw=0,source="mouse",method="family",order=1,mode="shared",assay="atac",epoch=2)
        self.assertEqual(rec["pass_skill"],1)
        self.assertEqual([r["pass_skill"] for r in per_output(rec,y,p,q)], [0,1,1,1])
        rec["test"] = 0.
        with self.assertRaises(ValueError):
            list(per_output(rec,y,p,q))
