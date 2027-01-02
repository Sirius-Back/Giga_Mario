import unittest

import numpy as np

from tissue_fit import select,features,scores


class Heads(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(select("atac")+select("ctcf"),select("shared"))

    def test_scaling(self):
        x=np.arange(20.).reshape(4,5)
        z=features(x,[0,1])
        x[2:]*=4
        np.testing.assert_array_equal(z[:2],features(x,[0,1])[:2])

    def test_direction(self):
        y=np.zeros((4,8))
        p=y.copy()
        p[-1,:4]=1
        a,b=scores(y,p,dict(train=[0],val=[1],source_val=[2],zsv=[3]),"shared")
        self.assertEqual((a["gap"],b["gap"]),(1,0))
