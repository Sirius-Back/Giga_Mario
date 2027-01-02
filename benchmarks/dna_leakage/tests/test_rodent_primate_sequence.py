import random
import unittest

from rodent_primate_sequence import RC, audit, oriented, summarize


def bases(seed):
    return bytes(random.Random(seed).choices(b"ACGT",k=300))


class CrossAssemblyWords(unittest.TestCase):
    def test_strict_bands_and_reverse(self):
        for n,band in ((209,"lt70"),(210,"70to80"),(239,"70to80"),(240,"ge80")):
            target=b"T"*n+b"G"*(300-n)
            self.assertEqual(oriented(b"a"*300,target,1),(n,band))
        self.assertEqual(oriented(b"N"*300,b"C"*300,0),(-1,"invalid"))
        with self.assertRaises(ValueError):
            oriented(b"A"*299,b"C"*300,0)

    def test_cross_strand_links_propagate(self):
        data=[dict(pair=i,joint=g,reverse=0) for i,g in enumerate([0,1,1,3])]
        pairs=[(bases(i),bases(i+10)) for i in range(4)]
        pairs[1]=(bases(0)[:41].translate(RC)[::-1]+bases(1)[41:],bases(11))
        rows,_=audit(data,pairs,[("pair",bases(12)[-41:])])
        self.assertEqual([r["group"] for r in rows],[0,0,0,3])
        self.assertEqual([r["retained"] for r in rows],[0,0,0,1])
        self.assertEqual(list(summarize(rows))[10]["pairs"],1)

    def test_invalid_quarantines_whole_group(self):
        data=[dict(pair=i,joint=0,reverse=1) for i in range(2)]
        rows,_=audit(data,[(bases(1),bases(2)),(bases(3),b"N"*300)],[("old",bases(8))])
        self.assertEqual([r["retained"] for r in rows],[0,0])
        self.assertEqual(list(summarize(rows))[5]["groups"],0)

    def test_missing_partner(self):
        with self.assertRaises(ValueError):
            audit([dict(pair=0,joint=0,reverse=0)],[],[("old",bases(1))])
