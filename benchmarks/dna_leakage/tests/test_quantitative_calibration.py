import unittest

import numpy as np

from quantitative_calibration import (ROLES,SEEDS,SIZES,TARGET,decompose,evaluate,moments,policies)


class QuantitativeCalibration(unittest.TestCase):
    def setUp(self):
        self.q={k:np.arange(5*i,5*i+5) for i,k in enumerate(ROLES)}
        self.support=np.arange(25,175)

    def test_components_and_order(self):
        y=np.array([1.,2.,3.,5.])
        pred=np.array([2.,1.,3.,6.])
        stats=moments(y,pred)
        r=decompose(stats,-.3,1.3,4.)
        self.assertAlmostEqual(r["loss"],np.square(1.3*pred-.3-y).mean())
        self.assertAlmostEqual(r["null"],np.square(y-4.).mean())
        self.assertAlmostEqual(r["centered"],np.var(1.3*pred-y))
        self.assertAlmostEqual(r["rho"],.8)
        self.assertTrue(np.isnan(decompose(stats,1.,0.,4.)["rho"]))
        self.assertAlmostEqual(decompose(moments(y,pred-8),7.7,1.,4.)["centered"],np.var(pred-y))
        with self.assertRaises(ValueError):
            decompose(stats,0.,-1.,4.)

    def test_support_is_nested_and_disjoint(self):
        p=list(policies(self.q,self.support))
        self.assertEqual(len(p),3+len(SEEDS)*len(SIZES)*2)
        for seed in SEEDS:
            group=[x for _,_,s,x in p if s==seed]
            for a in group:
                np.testing.assert_array_equal(a,group[-1][:len(a)])
        for k in ROLES:
            with self.assertRaises(ValueError):
                list(policies(self.q,np.r_[self.support,self.q[k][:1]]))
        with self.assertRaises(ValueError):
            list(policies(self.q,np.r_[self.support,self.support[0]]))

    def test_evaluation_labels_cannot_change_calibration(self):
        p=np.arange(175,dtype=float)/10
        y=p+1.
        def compute(y):
            r={}
            for k in TARGET:
                ix=self.q[k]
                r[k]=np.square(y[ix]-p[ix]).mean()
                r[k+"_rho"]=1.
                r[k+"_null"]=np.square(y[ix]-y[self.q["train"]].mean()).mean()
            return list(evaluate(y,p,self.q,self.support,r))
        a=compute(y)
        y[self.q["zsv"]]+=10
        b=compute(y)
        for x,t in zip(a,b):
            self.assertEqual((x["intercept"],x["slope"]),(t["intercept"],t["slope"]))
            self.assertAlmostEqual(x["val_loss"],t["val_loss"])
            self.assertGreater(t["zsv_loss"],x["zsv_loss"])
            self.assertAlmostEqual(t["gap_loss"],t["gap_bias2"]+t["gap_centered"])
            if x["kind"]!="raw":
                self.assertAlmostEqual(x["zsv_loss"],0.)
