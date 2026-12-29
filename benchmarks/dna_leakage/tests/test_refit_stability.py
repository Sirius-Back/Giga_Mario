import unittest

import numpy as np

from refit_stability import (ARMS, RULES, SLOTS, effect, key, paired,
                             panel_keys, relative_skill, stats, stopping, summarize)


def example(skills=(.10,.11,.13,.14),failed=False):
    four=[]
    # Validation gap is negative. Test reverses the absolute-gap conclusion.
    for i,(z,v,t) in enumerate(((.30,.42,.31),(.26,.32,.37),(.25,.33,.31),(.25,.32,.29))):
        four.append(dict(source="mouse",target="human",assay="atac",tissue="lung",arch="bpnet_lite",
                         endpoint="level",stratum="all",stage="selected",slot=20,epoch=4,
                         source_qc="none",target_qc="none",mode="atac" if i<2 else "shared",
                         method=ARMS[i%2],zsv=z,val=v,test=t,selection_skill=skills[i],
                         vt=1,pass_skill=int(i!=3 or not failed),available=1,val_n=6,test_n=6,zsv_n=7,
                         gap=z-v,absolute_gap=abs(z-v),test_gap=z-t,absolute_test_gap=abs(z-t),
                         val_null=.5,test_null=.5,zsv_null=.5))
    tags={("mouse",a):dict(assignment=a,unique_train=7,val_kin=i,test_kin=i,zsv_kin=0)
          for i,a in enumerate(ARMS)}
    checks={(key(four[0]),mode):{k:str(v) for k,v in effect(rows).items()} for mode,rows in
            (("atac",four[:2]),("shared",four[2:]),("single_minus_joint",four))}
    return four,tags,checks


class Refits(unittest.TestCase):
    def test_signed_gap_and_independent_test(self):
        a,b=paired(*example())
        self.assertAlmostEqual(a["delta_zsv"],.04)
        self.assertAlmostEqual(a["delta_gap"],-.06)
        self.assertAlmostEqual(a["delta_absolute_gap"],.06)
        self.assertEqual(a["both"],1)
        self.assertEqual(a["all_matched"],1)
        self.assertEqual(b["both"],0)
        s=stats([a,b])
        self.assertEqual(s["delta_zsv_ties"],1)
        self.assertEqual(s["both_and_test"],0)
        self.assertEqual(s["full_output_matched_both"],1)
        self.assertAlmostEqual(a["hf_val_skill"],.16)
        self.assertAlmostEqual(relative_skill(dict(endpoint="shape",zsv=.2,zsv_null=.5,zsv_uniform=.4),"zsv"),.5)

    def test_distinct_matching_questions(self):
        for args in (dict(failed=True),dict(skills=(.1,.1,.3,.3))):
            a,b=paired(*example(**args))
            self.assertEqual((a["full_output_matched"],a["four_matched"],a["all_matched"]),(1,0,0))
            self.assertEqual(stats([a,b])["both"],1)
        a,b=paired(*example((.1,.3,.1,.3)))
        self.assertEqual((a["full_output_matched"],a["four_matched"],a["all_matched"]),(0,1,0))

    def test_receipt_and_epoch(self):
        four,tags,checks=example()
        checks[key(four[0]),"atac"]["delta_zsv"]="0"
        with self.assertRaises(ValueError):
            list(paired(four,tags,checks))
        four[0].update(stage="common",epoch=5)
        with self.assertRaises(ValueError):
            list(paired(four,tags,checks))

    def test_incomplete_and_tied_signs(self):
        a,b=paired(*example())
        index={(i,s):dict(a,slot=i,stage=s) for i in SLOTS for s in RULES}
        index[20,"common"].update(estimable=0,both=None,delta_zsv=np.nan)
        index[21,"last"].update(delta_zsv=-1,both=0)
        index[22,"common"].update(delta_zsv=0,both=0)
        r=stopping(index,RULES)
        self.assertEqual((r["complete"],r["both_all"],r["delta_zsv_flip"]),(19,17,1))
        self.assertEqual(stats(list(index.values()))["estimable"],59)
        del index[21,"last"]
        with self.assertRaises(ValueError):
            stopping(index,RULES)
        with self.assertRaises(ValueError):
            summarize([a,a])

    def test_expected_grid(self):
        keys=list(panel_keys())
        self.assertEqual(len(keys),len(set(keys)))
        self.assertEqual(len(keys),568)
        self.assertEqual(sum(r[4]=="binary" for r in keys),88)
        self.assertEqual(len({r[:-1] for r in keys}),200)
        self.assertFalse(any(r[4]=="binary" and r[2]!="macro" and r[-1]=="common" for r in keys))
