import hashlib
import unittest
from role_resampling import ROLES, index_ledger, describe, ordered, record_slot


class Resampling(unittest.TestCase):
    def setUp(self):
        self.blocks=list("abcdefghij")
        self.base={k:[2*i,2*i+1] for i,k in enumerate(ROLES)}
        self.draw=dict(self.base,val=[4,4],test=[7,7])

    def audit(self,queries):
        plans=[]
        refs={}
        ledger={}
        for sp,m,q in queries:
            tag=dict(source=sp,method=m,slot=20)
            plans.append((tag,q))
            sha=hashlib.sha256(b"".join(ordered(q[k]) for k in ROLES)).hexdigest()
            ledger[sp,m,20]=dict(tag,slot="20",assignment=sha)
            refs[sp,m]=self.base
        return record_slot(plans,refs,self.blocks,ledger)

    def test_paired_does_not_mean_fixed(self):
        out=self.audit([("human","a",self.draw),("human","b",self.draw)])
        rows=[r for r in out if r["role"]=="test"]
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["ordered"],rows[1]["ordered"])
        self.assertNotEqual(rows[0]["ordered"],rows[0]["reference"])
        self.assertEqual(rows[0]["effective"],1)
        self.assertEqual((rows[0]["omitted"],rows[0]["maximum"]),(1,2))

    def test_rejects_order_change_with_same_counts(self):
        with self.assertRaisesRegex(ValueError,"Unpaired"):
            self.audit([("human","a",self.draw),("human","b",dict(self.draw,zsv=[9,8]))])

    def test_rejects_omitted_group_reused_in_other_species(self):
        with self.assertRaisesRegex(ValueError,"multiplicity"):
            self.audit([("human","a",self.draw),("mouse","a",self.base)])

    def test_reference_membership_and_independence(self):
        with self.assertRaises(ValueError):
            describe([0,2],[0,1],self.blocks)
        with self.assertRaises(ValueError):
            describe([0,0],[0,1],["a","a"])

    def test_text_slot_is_typed_for_verification_only(self):
        r=dict(source="human",method="family",slot="20")
        def verify(rows):
            self.assertEqual(rows[0]["slot"],20)
        result=index_ledger([r],verify)
        self.assertEqual(result["human","family",20]["slot"],"20")
        with self.assertRaises(ValueError):
            index_ledger([dict(r,slot="20.5")],verify)
