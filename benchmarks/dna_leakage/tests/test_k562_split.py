import unittest

from k562_split import neighbours,pack


class SplitTests(unittest.TestCase):
    def test_components(self):
        rows=[dict(chrom="chr1",start=i,dna=s*200) for i,s in [(0,"A"),(300,"C"),(4000,"T")]]
        self.assertEqual(len(set(neighbours(rows).values())),1)
        self.assertEqual(len(set(neighbours(rows,41,0).values())),2)

    def test_independent(self):
        g={i:i//2 for i in range(800)}
        seen=set()
        for d,z in pack(g,100):
            for q in (d,z):
                f={g[i] for i in q}
                self.assertFalse(seen&f)
                seen.update(f)
