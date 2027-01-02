import unittest
from collections import Counter
import numpy as np
from liver_refit import resample


class PairedBlocks(unittest.TestCase):
    def test_strata_and_reciprocal_multiplicity(self):
        blocks=list("abcdabcd")
        plans={"a":dict(train=np.arange(4),test=np.array([4,5,6])),
               "b":dict(train=np.array([6,5,4]),test=np.array([3]))}
        for seed in range(10):
            res,n,s=resample(blocks,plans,seed)
            self.assertEqual((n,s),(2,1))
            self.assertEqual(len(res["a"]["train"]),4)
            self.assertEqual(res["a"]["train"][-1],3)
            self.assertEqual(Counter(res["a"]["test"]),Counter(res["b"]["train"]))
            self.assertEqual(Counter(res["a"]["test"]-4),Counter(res["a"]["train"][:-1]))
        with self.assertRaises(ValueError):
            resample(blocks,{"x":dict(train=[0,4])},1)
