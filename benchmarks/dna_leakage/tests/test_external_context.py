import unittest

from external_context import distances,overlap


class Width(unittest.TestCase):
    def test_strict_half_open(self):
        def row(x,sp="mouse",chrom="chr1"):
            return dict(start=x,species=sp,chrom=chrom)
        d=distances([row(x) for x in (100,401,600,700)],
                    [row(400),row(100,"human"),row(700,chrom="chr2")])
        self.assertEqual(d,[300,1,200,300])
        self.assertEqual(overlap(d,300),2)
        self.assertEqual(overlap(d,300,1),4)
        self.assertEqual(overlap(distances([row(0)],[]),300),0)
        with self.assertRaises(ValueError):
            overlap(d,300,-1)
