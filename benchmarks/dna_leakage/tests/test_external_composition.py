import unittest

import numpy as np
from external_composition import residual,pad


class Composition(unittest.TestCase):
    def test_external_rows_do_not_enter_projection(self):
        rng=np.random.default_rng(42)
        c=rng.normal(size=(25,2))
        x=c@rng.normal(size=(2,4))+3
        tr=np.arange(20)
        np.testing.assert_allclose(residual(x,c,tr),0,atol=1e-10)
        x[20:]+=4
        np.testing.assert_allclose(residual(x,c,tr)[tr],0,atol=1e-10)
        np.testing.assert_allclose(residual(x,c,tr)[20:],4)
        padded=pad(c)
        self.assertEqual(padded.shape,(25,256))
        self.assertTrue(np.all(padded[:,2:]==0))
