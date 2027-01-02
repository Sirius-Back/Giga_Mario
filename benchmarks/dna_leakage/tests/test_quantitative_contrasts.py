from itertools import product
import unittest

import numpy as np

from quantitative_contrasts import (ARCHS, ARMS, CHANNELS, ENDPOINTS, ROLES, STAGES, cell_index,
                                    comparisons, counts, effect, losses, role_data, validate)
from quantitative_metrics import score
from quantitative_replay import replay_tag


def example(z,val,skill=.5):
    raw=dict(zsv=z,val=val,test=val,available="1")
    return dict(losses(raw,"all"),available=1,pass_skill=1,vt=1,selection_skill=skill,
                val_n=100,test_n=100,zsv_n=50)


class PairedEffects(unittest.TestCase):
    def test_signed_and_absolute_interactions(self):
        a,b,c,d=example(.30,.20),example(.22,.28,.7),example(.31,.35),example(.29,.30,.7)
        two=effect([a,b])
        self.assertAlmostEqual(two["delta_gap"],.16)
        self.assertAlmostEqual(two["delta_absolute_gap"],.04)
        self.assertEqual((two["both"],two["full_output_matched"]),(1,0))
        four=effect([a,b,c,d])
        self.assertAlmostEqual(four["delta_zsv"],.06)
        self.assertAlmostEqual(four["delta_gap"],.19)
        self.assertAlmostEqual(four["delta_absolute_gap"],.01)
        self.assertEqual(four["full_output_matched"],1)
        self.assertEqual(effect([a,b,dict(c,pass_skill=0),d])["full_output_matched"],0)
        self.assertEqual(effect([a,b,dict(c,selection_skill=.6),d])["full_output_matched"],0)

    def test_missing_coverage_and_no_artificial_win(self):
        a=example(.1,.05)
        b=example(.2,.19)
        self.assertEqual(effect([a,b])["both"],0)
        with self.assertRaises(ValueError):
            effect([a,dict(b,test_n=97)])
        missing=dict(a,available=0,pass_skill=0,vt=0,**losses(dict(available="0"),"all"))
        r=effect([a,missing])
        self.assertIsNone(r["both"])
        self.assertEqual(r["estimable"],0)
        empty=dict(a,zsv=np.nan,gap=np.nan,absolute_gap=np.nan,zsv_n=0)
        s=effect([empty,empty])
        self.assertEqual((s["available"],s["estimable"],s["both"]),(1,0,None))
        self.assertTrue(np.isnan(r["delta_absolute_gap"]))
        self.assertEqual((r["available"],r["full_output_pass"]),(0,0))

    def test_expected_arms_and_direction(self):
        for arms,n in ((ARMS,34),((*ARMS,"family_gc"),50)):
            rows=list(comparisons(arms,"ctcf"))
            self.assertEqual(len(set(r[:-1] for r in rows)),n)
            for axis,arch,mode,arm,first,second,group in rows:
                self.assertTrue(set(group)<=set(product(ARCHS,("ctcf","shared"),arms)))
                if axis=="interaction":
                    self.assertEqual(group,[(arch,m,f) for m in ("ctcf","shared") for f in (first,second)])
                if axis=="composition":
                    self.assertEqual(group,[("gc_cpg",mode,arm),("bpnet_lite",mode,arm)])


class CellCoverage(unittest.TestCase):
    def setUp(self):
        self.q={k:np.arange(6*j,6*j+6) for j,k in enumerate(ROLES)}
        self.q["train"][0]=1
        self.n=np.tile(np.array([1,0,9,10,19,20]),5)
        self.ends=np.repeat(self.n[:,None],8,axis=1)
        self.tag=dict(train_n=6,unique_train=5,slot=0,method="family",assignment="ordered",
                      source="mouse",val_kin=0,test_kin=0)
        y=np.log1p(self.n)
        p=np.eye(60)[np.arange(30)]*(self.n>0)[:,None]
        pred=np.full((30,60),1/60.)
        stats=score(y,p,self.n,y,pred,self.q)
        self.rows=[]
        for c,(e,r),stage in product(CHANNELS,zip(ENDPOINTS,stats),STAGES):
            for mode in (c.split("_")[0],"shared"):
                item=dict(**replay_tag(self.tag,self.q["train"]),arch="gc_cpg",channel=c,mode=mode,
                          endpoint=e,stage=stage,epoch=20,available=1,**r)
                self.rows.append({k:str(v) for k,v in item.items()})

    def test_full_metadata_and_strata(self):
        data=cell_index(self.rows,self.tag,self.q,"gc_cpg",self.ends)
        self.assertEqual(len(data),64)
        def one(endpoint,s):
            return role_data({("gc_cpg","family"):data},"gc_cpg","atac","family",
                             (CHANNELS[0],endpoint,"selected"),s)
        self.assertEqual(one("level","all")["train_n"],6)
        self.assertEqual(one("shape","all")["train_n"],4)
        self.assertAlmostEqual(one("shape","all")["train_empty_fraction"],2/6)
        self.assertEqual(one("shape","10_19")["val_n"],2)
        self.assertEqual(one("shape","1_9")["train_n"],1)
        self.assertEqual(one("shape","20_plus")["zsv_n"],1)
        self.assertEqual(one("level","all")["pass_skill"],1)
        self.assertEqual(one("shape","all")["pass_skill"],0)

    def test_reject_incomplete_or_inconsistent_pairing(self):
        for rows in (self.rows[:-1],self.rows+[self.rows[0]]):
            with self.assertRaises(ValueError):
                cell_index(rows,self.tag,self.q,"gc_cpg",self.ends)
        for k,bad in (("assignment","other"),("pass_skill","0"),("train_n","5"),("test_rho","-1"),
                      ("absolute_gap",".5"),("epoch","21")):
            with self.assertRaises(ValueError,msg=k):
                cell_index([dict(self.rows[0],**{k:bad}),*self.rows[1:]],self.tag,self.q,"gc_cpg",self.ends)

    def test_source_has_no_shape(self):
        self.ends[self.q["source_val"]]=0
        den=counts(self.ends,self.q,CHANNELS[0],"shape")
        row=dict(endpoint="shape",stage="selected",available="0",epoch="",pass_skill="0",
                 val="",test="",zsv="",gap="",test_gap="",absolute_gap="",absolute_test_gap="")
        self.assertEqual(validate(row,den)["pass_skill"],0)
        with self.assertRaises(ValueError):
            validate(dict(row,epoch="20"),den)
