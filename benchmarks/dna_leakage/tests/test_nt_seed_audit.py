import unittest

import numpy as np

from nt_seed_audit import spectrum,composition,matching


class EncoderAudit(unittest.TestCase):
    def test_entropy_of_covariance_spectrum(self):
        x=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        s=spectrum(x)
        self.assertAlmostEqual(s["rank"],2.)
        self.assertAlmostEqual(s["leading"],.5)
        self.assertAlmostEqual(s["total_variance"],1.)
        self.assertAlmostEqual(spectrum(np.repeat(x[:,:1],5,axis=1))["rank"],1.)
        self.assertEqual(spectrum(x*0)["rank"],0.)
        with self.assertRaises(ValueError):
            spectrum(np.array([[np.inf],[1.]]))

    def test_probe_does_not_depend_on_unused_examples(self):
        x=np.arange(100,dtype=float).reshape(50,2)
        tr,sv=np.arange(30),np.arange(30,40)
        a=composition(x,x,tr,sv)
        self.assertTrue((a>.99).all())
        x[40:]=np.nan
        np.testing.assert_allclose(a,composition(x,x,tr,sv))
        with self.assertRaises(ValueError):
            composition(x,x,tr,tr)

    def test_identical_assignments_and_unique_index(self):
        r=dict(draw="3",source="human",method="family",order="155400",seed="156803",mode="shared",
               assay="atac",stage="selected",assignment="same")
        matching([r],[dict(r,epoch=50)])
        for rows in ([dict(r,seed="0")],[dict(r,assignment="another")],[r,r],[]):
            with self.assertRaises(ValueError):
                matching([r],rows)
