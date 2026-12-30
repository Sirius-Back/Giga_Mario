import unittest
from itertools import permutations

import numpy as np

from forecast_pairing import BASE, decompose, groups
from quantitative_metrics import divergence


class FixedForecasts(unittest.TestCase):
    def test_exact_scalar_pairing(self):
        y=np.array([0.,0.,1.,.5])
        p=np.array([.3,.3,.7,.5])
        d=decompose(y,p,.1)
        self.assertAlmostEqual(d["crossed"],np.mean([(y-perm)**2 for perm in permutations(p)]))
        self.assertAlmostEqual(d["spread_cost"],p.var())
        self.assertAlmostEqual(d["total"],d["mean_gain"]+d["pairing_gain"]-d["spread_cost"])
        self.assertAlmostEqual(d["net"],d["pairing_gain"]-d["spread_cost"])

    def test_positive_gain_without_information(self):
        d=decompose([.5,.4,.6],[.5]*3,.1)
        self.assertGreater(d["total"],0)
        self.assertAlmostEqual(d["net"],0)
        self.assertAlmostEqual(d["pairing_gain"],0)
        self.assertAlmostEqual(d["crossed"],d["observed"])

    def test_profile_exact_cartesian_average(self):
        y=np.array([[0,1,0],[0,1,0],[.5,0,.5],[1,0,0.]])
        p=np.array([[.2,.7,.1],[.2,.7,.1],[0.,0.,1],[1,0,0]])
        d=decompose(y,p,[.4,.4,.2])
        self.assertAlmostEqual(d["crossed"],divergence(y[:,None,:],p[None,:,:]).mean())
        self.assertAlmostEqual(d["total"],d["mean_gain"]+d["net"])
        self.assertGreater(d["pairing_gain"],0)
        self.assertGreaterEqual(d["spread_cost"],0)
        with self.assertRaises(ValueError):
            decompose(y,p*2,[.4,.4,.2])

    def test_masks_and_empty(self):
        self.assertTrue(np.isnan(decompose([],[],.5)["total"]))
        with self.assertRaises(ValueError):
            decompose([0,1],[0],.5)
        with self.assertRaises(ValueError):
            decompose([0,1],[0,np.nan],.5)
        d=decompose([[1.,0.]],[[.1,.9]],[0.,1.])
        self.assertAlmostEqual(d["net"],0)
        self.assertAlmostEqual(d["pairing_gain"],0)

    def test_query_membership_and_exposure(self):
        blocks=np.array([0,1,1,2,3,4])
        hf=dict(train=[1],val=[2,2,3],test=[4],zsv=[5])
        q=dict(hf,train=[0])
        _,ref,actual=groups(q,hf,blocks,"family")["val"]
        self.assertEqual(ref.tolist(),[True,True,False])
        self.assertFalse(actual.any())
        self.assertEqual(groups(hf,hf,blocks,BASE)["val"][2].sum(),2)
        with self.assertRaises(ValueError):
            groups(hf,hf,blocks,"family")
        with self.assertRaises(ValueError):
            groups(dict(q,train=[5]),hf,blocks,"family")
        with self.assertRaises(AssertionError):
            groups(dict(q,val=[3,2,2]),hf,blocks,"family")

    def test_receipt_is_relative_to_contrasts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from forecast_pairing import quantitative_scores
        from intervention import verified
        from profile_panel import sha
        from zsv import save

        with TemporaryDirectory() as root:
            base=Path(root)/"slot_20"
            d=base/"contrasts"
            d.mkdir(parents=True)
            data=d/"observed.tsv"
            data.write_text("i\n"+"1\n"*2560)
            (base/"observed.tsv").write_text("wrong path")
            save(d,[dict(slot=20)],observed=sha(data))
            m,_=verified(d)
            ref={"contrasts":m["scores_sha256"]}
            _,records=quantitative_scores(base,ref)
            self.assertEqual(len(records),2560)
            data.write_text("tampered")
            with self.assertRaises(ValueError):
                quantitative_scores(base,ref)
