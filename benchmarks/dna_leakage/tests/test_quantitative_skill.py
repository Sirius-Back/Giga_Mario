import unittest

import numpy as np

from quantitative_skill import contrast, estimate, interval, weights


class ConditionalSkill(unittest.TestCase):
    def test_clusters_keep_members_and_multiplicity(self):
        w,n=weights(["a","a","b"],125,300)
        self.assertEqual(n,2)
        np.testing.assert_array_equal(w[:,0],w[:,1])
        np.testing.assert_array_equal(w[:,0]+w[:,2],2)
        np.testing.assert_array_equal(w,weights(["a","a","b"],125,300)[0])
        v=estimate(w,np.array([[0.],[1.],[5.]]),np.ones(3,bool))
        self.assertEqual(v[0,0],2)
        self.assertEqual(set(v[:,0]),{.5,2.,5.})

    def test_empty_draws_and_stronger_reference(self):
        w=np.array([[1,1],[2,0],[0,2]],float)
        x=estimate(w,np.array([[1.,2.,3.],[1.,4.,.5]]),np.array([True,True]))
        gain=np.min(x[:,1:],axis=1)-x[:,0]
        np.testing.assert_allclose(gain,[.75,1.,-.5])
        x=estimate(w,np.array([[1.,2.]]),np.array([True,False]))
        self.assertTrue(np.isnan(x[2]).all())
        self.assertEqual(interval(x[:,0])["draws"],1)
        with self.assertRaises(ValueError):
            estimate(w,np.ones((2,2)),np.array([True,False]))

    def test_gap_sign_and_draw_pairing(self):
        a=dict(zsv=np.array([.3,.4,.5]),val=np.array([.2,.3,.4]),test=np.array([.5,.4,.3]))
        b=dict(zsv=np.array([.2,.3,.4]),val=np.array([.25,.35,.45]),test=np.array([.2,.3,.4]))
        r=contrast(a,b)
        self.assertAlmostEqual(r["delta_zsv_lo"],.1)
        self.assertAlmostEqual(r["delta_gap_point"],.15)
        self.assertAlmostEqual(r["delta_abs_gap_point"],.05)
        self.assertAlmostEqual(r["delta_abs_test_gap_point"],.2)
        self.assertAlmostEqual(r["delta_zsv_hi"],.1)
