import random
import unittest

from intergenic_history import RC, screen, words


def pair(i,a,b,start=None,parent=None):
    if start is None:
        start=i*10000
    return [("pair",i,"human","chr1",start,i if parent is None else parent,a),
            ("pair",i,"mouse","chr2",i*10000,i,b)]


def old(s,sp="mm39",start=0):
    return [("v04/windows",0,sp,"chr1",start,0,s)]


class Quarantine(unittest.TestCase):
    def setUp(self):
        gen=random.Random(243)
        self.s=[bytes(gen.choices(b"ACGT",k=300)) for _ in range(10)]

    def test_exact_strand_and_gaps(self):
        s=self.s[0].lower()+b"N"+b"c"*40
        self.assertEqual(len(list(words(s))),260)
        self.assertEqual(set(words(s)),set(words(s.upper().translate(RC)[::-1])))
        self.assertFalse(list(words(b"C"*40+b"N"+b"G"*40)))

    def test_hit_propagates_by_sequence_then_parent(self):
        a,b,c,d,e,f,g,h,*_=self.s
        data=pair(0,a,b)+pair(1,b,c,parent=2)+pair(2,d,e)+pair(3,f,g)+old(a[:41].translate(RC)[::-1])
        out,rows=screen(lambda:data,300)
        self.assertEqual([out[k] for k in ("shared","history","overlap","kept","coarse_kept")],[2,1,0,2,1])
        self.assertEqual([r["keep"] for r in rows],[0,0,1,1])
        self.assertEqual([r["keep_coarse"] for r in rows],[0,0,0,1])

    def test_half_open_and_component_quarantine(self):
        a,b,c,d,e,f,g,h,*_=self.s
        data=pair(0,a,b)+pair(1,c,d,299)+pair(2,e,f,599)+old(g,"human",-299)
        out,rows=screen(lambda:data,300)
        self.assertEqual([out[k] for k in ("overlap","history","kept")],[1,0,1])
        self.assertEqual(rows[1]["local"],0)
        self.assertEqual(rows[2]["keep"],1)

    def test_ambiguous_flank_and_short_context(self):
        a,b,c,d,*_=self.s
        data=pair(0,b"N"*907+a+b"A"*907,b"C"*907+b+b"G"*907)+pair(1,c,d)
        self.assertEqual(screen(lambda:data,300)[0]["kept"],2)
        long=screen(lambda:data,2114)[0]
        self.assertEqual((long["pairs"],long["ambiguous"],long["kept"]),(1,1,0))

    def test_repeated_word_within_pair_and_across_pairs(self):
        a,b,*_=self.s
        data=pair(0,a,a)+pair(1,b,a)+old(a)
        out,rows=screen(lambda:data,300)
        self.assertEqual((out["history"],out["shared"],out["v04"]),(2,2,2))
        self.assertEqual([r["history"] for r in rows],[1,1])
        self.assertEqual(screen(lambda:pair(0,a,a),300)[0]["shared"],0)

    def test_missing_partner(self):
        with self.assertRaises(ValueError):
            screen(lambda:pair(0,*self.s[:2])[:1],300)
