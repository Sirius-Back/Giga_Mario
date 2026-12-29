import random
import unittest

from intergenic_repeats import (RC, composition, extended, inspect, kmers,
                                 location, lookup, retained)


def archive(*items):
    for i,(name,seq) in enumerate(items):
        yield (name,i,b"x",b"x",0,b".",seq)


class Repeats(unittest.TestCase):
    def setUp(self):
        self.x=bytes(random.Random(78).choices(b"ACGT",k=81))

    def test_offsets_after_gaps_and_at_boundaries(self):
        self.assertEqual(list(kmers(b"N"+b"c"*41)),[(1,b"C"*41)])
        self.assertEqual([location(j) for j in (866,867,906,907,1166,1167,1206,1207)],
                         ["flank","edge","edge","center","center","edge","edge","flank"])
        self.assertEqual(extended(b"N"+self.x[1:],20),(None,False))
        self.assertEqual(extended(self.x,19),(None,False))

    def test_reverse_complement_and_record_frequency(self):
        rc=self.x.translate(RC)[::-1]
        idx=lookup([self.x],archive(("v05/map",rc+rc)))
        f=inspect([self.x],idx)["all"]
        self.assertTrue({"hit","clear_both","extended_clear_rare","one_record","complex"}<=f)
        self.assertNotIn("ten_records",f)
        idx=lookup([self.x],archive(*[("v05/map",rc)]*10))
        f=inspect([self.x],idx)["all"]
        self.assertTrue({"extended_clear","ten_records"}<=f)
        self.assertNotIn("extended_clear_rare",f)

    def test_mask_is_not_inferred_for_old_promoters(self):
        for name,query,old,expected in (
                ("v04/windows",self.x,self.x,{"clear_query","uncertain_mask"}),
                ("v06/tissue",self.x,self.x.lower(),{"clear_query"}),
                ("v06/tissue",self.x.lower(),self.x,set())):
            f=inspect([query],lookup([query],archive((name,old))))["all"]
            self.assertEqual(f&{"clear_query","clear_both","uncertain_mask","extended_clear"},expected)
            self.assertTrue({"hit","extended"}<=f)

    def test_partial_mask_and_low_complexity(self):
        q=b"a"+b"A"*41
        f=inspect([q],lookup([q],archive(("v05/map",b"A"*41))))["all"]
        self.assertIn("clear_both",f)
        self.assertIn("simple",f)
        self.assertNotIn("complex",f)
        self.assertNotIn("extended",f)

    def test_mask_sensitivity_preserves_coordinate_and_indirect_exclusion(self):
        rows={i:dict(overlap=str(int(i==1)),ambiguous="0",local=i//2) for i in range(5)}
        hits={i:{"all":{"hit"} if i==3 else set()} for i in rows}
        self.assertEqual(retained(rows,hits,"local","hit"),{4})
        self.assertEqual(retained(rows,hits,"local","clear_query"),{2,3,4})

    def test_content_denominators(self):
        seqs={0:{"human":b"A"*907+b"cg"*150+b"A"*907}}
        r=composition({0},seqs,"human",300)
        self.assertEqual((r["gc"],r["cpg"],r["masked"]),(1,150/299,1))
