import unittest

import numpy as np

from unique_loci import select


class ReversedInsert(unittest.TestCase):
    def test_equal_assay_different_orientation(self):
        r=dict(dna="A"*200,chrom="chr1",start=1,strand="+",mpra=".5")
        q=dict(r,strand="-",dna="T"*200)
        tracks=dict(track=np.array([[1,2],[2,1]]))
        self.assertEqual(select([r,q],tracks),[0])
        with self.assertRaises(ValueError):
            select([r,dict(q,mpra=".6")],tracks)
        with self.assertRaises(ValueError):
            select([r,dict(q,start=2)],tracks)
        with self.assertRaises(AssertionError):
            select([r,q],dict(track=np.array([[1,2],[1,2]])))
