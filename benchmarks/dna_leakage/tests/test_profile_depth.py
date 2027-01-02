from itertools import combinations
import unittest

import numpy as np
from scipy.spatial.distance import jensenshannon

from profile_depth import conditional, summarize


def padded(counts):
    return np.pad(np.asarray(counts,dtype=int),((0,0),(0,60-len(counts[0]))))


def brute(a,b):
    # Enumerate assignments of individually distinguishable observations.
    mass=a+b
    labels=np.repeat(np.arange(len(mass)),mass)
    values=[]
    for group in combinations(range(len(labels)),int(a.sum())):
        x=np.bincount(labels[list(group)],minlength=len(mass))
        values.append(jensenshannon(x,mass-x)**2)
    return np.mean(values)


class ConditionalDepth(unittest.TestCase):
    def test_exact_enumeration_unequal_depths(self):
        a=padded([[1,0,0],[1,1,1],[0,2,3],[2,1,1]])
        b=padded([[0,1,0],[0,2,1],[0,0,2],[3,0,1]])
        d,obs,exp=conditional(a,b)
        np.testing.assert_array_equal(d,[1,3,2,4])
        np.testing.assert_allclose(exp,[brute(x,y) for x,y in zip(a,b)],atol=1e-14)
        np.testing.assert_allclose(obs,[jensenshannon(x,y)**2 for x,y in zip(a,b)],atol=1e-14)
        np.testing.assert_allclose(conditional(b,a)[2],exp,atol=1e-14)
        self.assertAlmostEqual(exp[0],np.log(2))

    def test_identical_distributions_may_have_negative_difference(self):
        x=padded([[5000,0],[2500,2500]])
        _,obs,exp=conditional(x,x)
        np.testing.assert_array_equal(obs,[0,0])
        self.assertAlmostEqual(exp[0],0.)
        self.assertGreater(exp[1],0.)
        self.assertLess(exp[1],.001)

    def test_mask_and_strata(self):
        a=padded([[0],[1],[9],[10],[19],[20]])
        b=padded([[100]]*6)
        row=dict(species="a",tissue="t",experiment="exp",assay="c",first="x",second="y",
                 qc="none",n=6,both=5,shape_js=0.)
        for k,n in (("1_9",2),("10_19",2),("20_plus",1)):
            row[k+"_n"]=n
            row[k+"_js"]=0.
        self.assertEqual([r["n"] for r in summarize(row,a,b)],[5,2,2,1])
        with self.assertRaises(ValueError):
            list(summarize(dict(row,both=6),a,b))
        self.assertEqual(len(conditional(a[:1],b[:1])[0]),0)

    def test_reject_invalid_counts(self):
        a=padded([[1,2]])
        for x in (a.astype(float),-a,a[:,:2]):
            with self.assertRaises(ValueError):
                conditional(a,x)
