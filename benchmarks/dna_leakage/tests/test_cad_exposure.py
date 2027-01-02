import unittest

from cad_exposure import INPUT, SPAN, contact, crosscheck, flags, starts


class CoordinateAudit(unittest.TestCase):
    def test_edge_shift(self):
        self.assertEqual(starts(13,SPAN+13),[13+i*INPUT for i in range(8)])
        self.assertEqual(starts(11,INPUT+12),[11]+[12]*7)
        with self.assertRaises(ValueError):
            starts(13,INPUT+12)

    def test_union_is_not_an_individual_context(self):
        xs=[300,300+INPUT]
        self.assertEqual(contact(xs,0),(0,0))
        self.assertEqual(contact(xs,1),(1,0))
        self.assertEqual(contact(xs,300),(1,1))
        self.assertEqual(contact(xs,INPUT),(1,1))
        self.assertEqual(contact(xs,INPUT+1),(1,0))
        self.assertEqual(contact(xs,300+2*INPUT),(0,0))

    def test_splits_overlap_after_expansion(self):
        idx={("chr1","train","bed"):[0],("chr1","train","loader"):starts(0,SPAN),
             ("chr1","test","bed"):[INPUT],("chr1","test","loader"):starts(INPUT,SPAN)}
        crosscheck(idx,{"chr1":SPAN})
        r=flags(idx,"chr1",INPUT+20)
        self.assertEqual((r["new_train"],r["new_full"],r["train_and_heldout"]),(1,1,1))
        self.assertEqual(flags(idx,"chrY",80)["loader_train"],0)
        idx["chr1","train","loader"].pop()
        with self.assertRaises(AssertionError):
            crosscheck(idx,{"chr1":SPAN})
