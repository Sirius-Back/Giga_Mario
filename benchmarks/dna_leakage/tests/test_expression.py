import unittest

import numpy as np
from expression import fit, gram, decomposition, assignment


class RNA(unittest.TestCase):
    def test_external_targets_are_inert(self):
        dna = ["ATG"*100,"GAA"*100,"CAG"*100,"CAA"*100]
        g = gram(dna,["M"*100,"E"*100,"Q"*100,"Q"*100])
        y = np.arange(32,dtype=float).reshape(4,8)
        code = (y % 2).astype(int)
        args = (g,np.array([0,1,0,1]),np.array([0,1]))
        left = fit(*args,y,code)
        y[2:] += 1000
        code[2:] ^= 1
        right = fit(*args,y,code)
        for k in left:
            np.testing.assert_array_equal(left[k],right[k])

    def test_anova(self):
        a,b,c = decomposition(np.array([[0.,2.],[1.,1.]]))
        self.assertAlmostEqual(a,b+c)

    def test_leak_veto(self):
        with self.assertRaises(ValueError):
            assignment({i:i for i in range(24)},1,list(range(24)),["A"*300]*26,
                       np.repeat(np.arange(13),2))
