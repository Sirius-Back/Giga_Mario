import unittest

import numpy as np

from external_boot import labels,resample,multiplier,deltas


class Families(unittest.TestCase):
    def test_share_across_genomes(self):
        g=labels([{"block":k} for k in [1,2,1,2,3]])
        for i in range(10):
            w=multiplier(g,i)
            self.assertEqual(w[0],w[2])
            self.assertEqual(w[1],w[3])
        q=resample({"val":np.array([1,2])},np.array([0,2,1]))
        self.assertEqual(list(q["val"]),[1,1,2])

    def test_absolute_before_average(self):
        w={k:np.ones((1,1)) for k in ["val","test","zsv"]}
        a={k:np.array([[.5,.5]]) for k in w}
        b=dict(a,val=np.array([[0.,1.]]))
        np.testing.assert_allclose(deltas({"family":a,"hf_w7_t25":b},w),[[0.,.5,0.,0.]])
