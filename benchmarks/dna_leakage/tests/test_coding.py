import unittest

import numpy as np
from coding import union,kernel,predict


class SequenceOnly(unittest.TestCase):
    def test_components(self):
        self.assertEqual(len(set(union({0:0,1:0,2:2},{0:0,1:1,2:1}).values())),1)
        with self.assertRaises(ValueError):
            union({1:2},{2:1})

    def test_feature_and_target_isolation(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("scipy required")
        g=kernel(["GGGAA","TTTTT","LLLLL","AAAAA","GGGAA"])
        np.testing.assert_allclose(g.diagonal(),1.)
        self.assertAlmostEqual(g[0,-1],1.)
        tr=np.arange(3)
        visible=np.arange(5)/5
        y=np.eye(5,dtype=int)
        future=visible.copy()
        pairs=list(predict(g,visible,y,future,tr))
        future[3:]=0
        y[3:]=1
        for (_,_,a),(_,_,b) in zip(pairs,predict(g,visible,y,future,tr)):
            np.testing.assert_array_equal(a,b)
