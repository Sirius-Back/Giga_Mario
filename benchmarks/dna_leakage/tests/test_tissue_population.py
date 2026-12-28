import unittest

import numpy as np

from tissue_population import cohorts,evaluate


class Population(unittest.TestCase):
    def test_allowed_overlap(self):
        names=("val","test","support","zsv","chrom","source_val")
        rows=[dict(block=i,chrom="chr1" if i==4 else "chr2",species="a" if i>=4 else "b") for i in range(7)]
        g={k:np.array([i]) for i,k in enumerate(names)}
        rows[6]["block"]=0
        cohorts(rows,"a",g,[6])
        rows[6]["block"]=3
        with self.assertRaises(ValueError):
            cohorts(rows,"a",g,[6])

    def test_selection(self):
        y=np.zeros((7,8))
        g={k:np.array([i]) for i,k in enumerate(("train","val","test","zsv","support","source_val","chrom"))}
        p=np.zeros((3,7,8))
        p[0,5]=1
        p[1,6]=1
        out=list(evaluate(p,y,g))
        self.assertEqual(out[1]["epoch"],2)
        self.assertEqual(out[1]["gap_chrom"],-1)
        p[1,3]=1
        self.assertEqual(list(evaluate(p,y,g))[1]["epoch"],2)
