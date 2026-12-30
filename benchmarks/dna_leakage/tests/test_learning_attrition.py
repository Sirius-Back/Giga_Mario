import unittest

from learning_attrition import ROLES, assess, cascade, pair_flags, summarize


def example(endpoint):
    r=dict(endpoint=endpoint,vt=1,pass_skill=1)
    for k in ROLES:
        r.update({k:1,k+"_null":2,k+"_rho":.2,k+"_auc":.6,k+"_uniform":1.2})
    return r


class LearningAttrition(unittest.TestCase):
    def test_strict_boundaries(self):
        for endpoint,metric,boundary in (("binary","auc",.5),("level","rho",0),("shape","uniform",1)):
            r=example(endpoint)
            r["source_val_"+metric]=boundary
            self.assertEqual(assess(r)["source_val"],1)
            r["test_"+metric]=boundary
            with self.assertRaises(ValueError):
                assess(r)
            r.update(vt=0,pass_skill=0)
            self.assertEqual(assess(r)["test"],0)

    def test_distinct_external_failure(self):
        r=example("shape")
        r.update(zsv_null=1,pass_skill=0)
        a=assess(r)
        x=cascade([pair_flags(a,a)])
        self.assertEqual((x["vt"],x["source_ok"],x["fail_external"],x["fail_balance"]),(1,1,1,0))

    def test_balance_across_stops(self):
        a=dict(assess(example("level")),skill=0.)
        x=[pair_flags(a,dict(a,skill=s)) for s in (.05,.051)]
        self.assertEqual(cascade(x[:1])["matched"],1)
        self.assertEqual(cascade(x)["fail_balance"],1)
        self.assertEqual(cascade([dict(x[0],train=0),x[1]])["fail_source"],1)
        failed=cascade([dict(x[0],test=0),dict(x[1],val=0)])
        self.assertEqual(failed["fail_both"],1)
        self.assertEqual(failed["fail_balance"],0)

    def test_incomplete_ledger(self):
        with self.assertRaises(ValueError):
            summarize([dict(source="mouse",assay="atac",arch="nt_tuned",endpoint="binary",
                            tissue="macro",axis="mode",condition="family",slot=20,stage="selected")])
