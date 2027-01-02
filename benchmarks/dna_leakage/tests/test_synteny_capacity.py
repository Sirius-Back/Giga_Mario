from collections import Counter
import io
import random
import unittest

from synteny_capacity import WIDTH, Block, Index, blocks, clear, components, candidates


class Regions(unittest.TestCase):
    def test_reverse_chain_gap_and_end(self):
        data="chain 9 chr1 6000 + 500 1220 chr2 8000 - 1000 1750 9\n300 20 50\n400\n"
        (_,a),(_,b)=blocks(io.StringIO(data),{},{})
        self.assertEqual(a.project(500),6700)
        self.assertEqual(b.project(820),6350)
        self.assertEqual(b.project(920),6250)
        with self.assertRaises(ValueError):
            b.project(921)
        for malformed in (data[:-5],data.replace("1750","1751"),data.replace("20 50","20 -1")):
            with self.assertRaises(ValueError):
                list(blocks(io.StringIO(malformed),{},{}))

    def test_index_matches_exhaustive_search(self):
        rng=random.Random(1625)
        rows=[]
        for i in range(50):
            x=rng.randrange(2000)
            rows.append(Block(x,x+WIDTH+rng.randrange(120),"chr1",500,False,i))
        idx=Index(rows)
        for x in range(2200):
            hits=[r for r in rows if r.left<=x and r.right>=x+WIDTH]
            self.assertEqual(idx.unique(x),hits[0] if len(hits)==1 else None)
        with self.assertRaises(ValueError):
            Index([Block(0,200,"chr2",0,True,0)])

    def test_gap_is_measured_from_edge(self):
        args=([5300,15700],[5400,16000],20000)
        self.assertTrue(clear(*args,10300+100,300))
        self.assertFalse(clear(*args,10399,300))
        self.assertFalse(clear(*args,10401,300))
        self.assertFalse(clear(*args,10400,2114))

    def test_roundtrip_and_orientation(self):
        f={"a":Index([Block(100,400,"b",800,True,3)])}
        sizes=({"a":3000},{"b":3000})
        genes=({"a":([],[])},{"b":([],[])})
        def back(x,neg):
            b={"b":Index([Block(800,1100,"a",x,neg,7)])}
            return list(candidates(f,b,sizes,genes,Counter()))
        self.assertEqual(back(100,True),[("a",100,"b",800,1,3,7,0)])
        self.assertFalse(back(101,True))
        self.assertFalse(back(100,False))

    def test_links_cross_species_and_remain_transitive(self):
        rows=[("a",0,"b",100,0,1,1,1),("a",299,"b",1000,0,2,2,1),
              ("a",600,"b",1299,0,2,3,1),("a",900,"b",1599,0,4,3,1)]
        self.assertEqual(sorted(components(rows,300).values()),[1,3])
        self.assertEqual(sorted(components(rows,300,True).values()),[1,3])
        self.assertEqual(list(components(rows,2114).values()),[4])
