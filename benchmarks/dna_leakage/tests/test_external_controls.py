import unittest

import numpy as np

from external_controls import EXTERNAL, draw, experiment, labels, losses, predict, split


class ExternalControls(unittest.TestCase):
    def test_interventions_hold_queries_constant(self):
        n=32
        x,family=draw(1529,n)
        initial=split(n,"absent","clean")
        for a in ("absent","present"):
            for b in EXTERNAL:
                tr,*queries=split(n,a,b)
                self.assertEqual(len(set(tr)),3*n)
                self.assertEqual(len(set(family[tr])),3*n)
                for q,q0 in zip(queries,initial[1:]):
                    np.testing.assert_array_equal(q,q0)
                self.assertEqual(len(set(tr)&set(queries[-1])),n//2 if b=="copy" else 0)
                self.assertEqual(len(set(family[tr])&set(family[queries[-1]])),0 if b=="clean" else n//2)
                self.assertEqual(len(set(family[tr])&set(family[queries[0]])),0 if a=="absent" else n//2)
        with self.assertRaises(ValueError):
            draw(1,17)

    def test_no_query_labels_or_ancestry_in_fit(self):
        x,f=draw(7,32)
        tr,*_=split(32,"present","clean")
        nn=np.resize(tr,len(x))
        near=np.ones(len(x),dtype=bool)
        for task,u,k,targets in labels(x,f,7):
            y=targets[-1]
            changed=y.copy()
            changed[np.setdiff1d(np.arange(len(x)),tr)]=np.nan
            for pred,other in zip(predict(u,y,k,tr,nn,near),predict(u,changed,k,tr,nn,near)):
                np.testing.assert_array_equal(pred,other)
                self.assertTrue(np.all(np.isfinite(pred)))
                self.assertEqual(pred.shape,y.shape)

    def test_diagnostics_and_negative_controls(self):
        rows=list(experiment(165400,64))
        self.assertEqual(len(rows),144)
        for r in rows:
            self.assertEqual(r["valid_zsv"],int(r["external"]=="clean"))
            self.assertEqual(r["abs_gap"],abs(r["val"]-r["zsv"]))
            self.assertEqual(r["test_gap"],r["zsv"]-r["test"])
            self.assertEqual(r["zsv_exact_rc"],32 if r["external"]=="copy" else 0)
            if r["signal"]=="rule":
                self.assertLess(r["zsv"],1e-20)
                self.assertTrue(r["learned"])
            if r["model"]=="rule_memory":
                self.assertLess(r["train"],1e-20)

    def test_loss_scales(self):
        self.assertEqual(losses(np.array([1.]),np.array([3.]),None)[0],4)
        for k,expected in [(2,1.),(4,2.)]:
            y=np.eye(k)[[[0]]]
            self.assertEqual(losses(y,np.eye(k)[[[1]]],k)[0],expected)
