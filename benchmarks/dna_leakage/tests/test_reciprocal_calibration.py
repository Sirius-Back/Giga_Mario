import unittest

import numpy as np
from reciprocal_calibration import reserve,ranked,correction


class Support(unittest.TestCase):
    def test_support_avoids_pool_and_collapses_ties(self):
        rows=[dict(block=j,species="human") for j in range(135)]
        rows[-1]["block"]=130
        data={"mouse_"+k:[j] for j,k in enumerate(("pool","source_val","val","test","zsv"))}
        data["mouse_support"]=range(135)
        self.assertEqual(list(reserve(rows,data,"mouse")),list(range(5,134)))
        rows[-1]["species"]="mouse"
        with self.assertRaises(ValueError):
            reserve(rows,data,"mouse")

    def test_monotonic_and_ties(self):
        y=np.array([[0,1],[1,0]])
        p=y*.2+.2
        a,b=correction(p,y,"shift")
        np.testing.assert_allclose((a+b*p).mean(0),y.mean(0))
        self.assertAlmostEqual(ranked(y,p),1)
        self.assertAlmostEqual(ranked(y,0*p),.5)
        with self.assertRaises(ValueError):
            ranked(y*0,p)
