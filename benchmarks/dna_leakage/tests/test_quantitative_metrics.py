import unittest

import numpy as np
from scipy.spatial.distance import jensenshannon

from quantitative_metrics import ROLES,divergence,matched,score,select_epoch


def panel():
    q={k:np.arange(5*j,5*j+5) for j,k in enumerate(ROLES)}
    ends=np.tile(np.array([0,1,9,10,20]),5)
    y=np.log1p(ends)
    shape=np.zeros((len(y),60))
    active=np.where(ends>0)[0]
    shape[active,active%5]=1.
    pred=shape.copy()
    pred[ends==0]=1/60
    return y,shape,ends,y.copy(),pred,q


class QuantitativeMetrics(unittest.TestCase):
    def test_reference_js_in_nats(self):
        x=np.eye(3)
        p=np.array([[0,1,0],[.5,.5,0],[0,0,1.]])
        np.testing.assert_allclose(divergence(x,p),jensenshannon(x,p,axis=1)**2)
        self.assertAlmostEqual(divergence(x,p)[0],np.log(2))

    def test_empty_promoters_remain_in_level(self):
        y,p,c,a,b,q=panel()
        a[q["zsv"][0]]=1.
        level,shape=score(y,p,c,a,b,q)
        self.assertAlmostEqual(level["gap"],.2)
        self.assertEqual(level["zsv_n"],5)
        self.assertEqual(shape["zsv_n"],4)
        self.assertEqual(shape["zsv_1_9_n"],2)
        self.assertEqual(shape["zsv_10_19_n"],1)
        self.assertEqual(shape["zsv_20_plus_n"],1)
        self.assertAlmostEqual(shape["zsv_empty_fraction"],.2)
        self.assertEqual(shape["gap"],0)
        self.assertEqual(level["pass_skill"],1)
        self.assertTrue(matched(shape,shape))

    def test_bootstrap_weight_and_signed_gap(self):
        y,p,c,a,b,q=panel()
        q["val"][0]=q["val"][1]
        a[q["val"][0]]+=1.
        level,shape=score(y,p,c,a,b,q)
        self.assertAlmostEqual(level["gap"],-.4)
        self.assertAlmostEqual(level["absolute_gap"],.4)
        self.assertEqual(shape["val_1_9_n"],3)
        q["test"][0]=q["val"][1]
        with self.assertRaises(ValueError):
            score(y,p,c,a,b,q)

    def test_undefined_roles_and_no_positive_training(self):
        y,p,c,a,b,q=panel()
        q["zsv"]=np.array([q["zsv"][0]])
        level,shape=score(y,p,c,a,b,q)
        self.assertEqual(level["pass_skill"],0)
        self.assertEqual(shape["pass_skill"],0)
        self.assertTrue(np.isnan(shape["gap"]))
        q["train"]=np.array([q["train"][0]])
        _,shape=score(y,p,c,a,b,q)
        self.assertTrue(np.isnan(shape["test_null"]))
        self.assertFalse(matched(shape,shape))

    def test_incomplete_predictions_are_rejected(self):
        y,p,c,a,b,q=panel()
        for bad in (b*0,b*np.nan):
            with self.assertRaises(ValueError):
                score(y,p,c,a,bad,q)
        c[0]=1
        with self.assertRaises(ValueError):
            score(y,p,c,a,b,q)

    def test_source_only_selection_and_matching(self):
        self.assertEqual(select_epoch([.7,.3,.3,.6]),2)
        self.assertIsNone(select_epoch([np.nan]*2))
        with self.assertRaises(ValueError):
            select_epoch([np.nan,.3])
        good=dict(selection_skill=.4,pass_skill=1)
        self.assertFalse(matched(good,dict(good,selection_skill=.46)))
        self.assertFalse(matched(good,dict(good,pass_skill=0)))
        self.assertTrue(matched(good,dict(good,selection_skill=.44)))

    def test_training_success_does_not_override_test(self):
        y,p,c,a,b,q=panel()
        a[q["test"]]=y[q["train"]].mean()
        b[q["test"]]=1/60
        level,shape=score(y,p,c,a,b,q)
        for out in (level,shape):
            self.assertEqual(out["train_pass"],1)
            self.assertEqual(out["test_pass"],0)
            self.assertEqual(out["pass_skill"],0)
        self.assertAlmostEqual(level["test_null"],level["test"])
        self.assertAlmostEqual(shape["test_uniform"],shape["test"])
