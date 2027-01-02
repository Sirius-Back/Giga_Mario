import unittest

import numpy as np

from quantitative_exposure import differences, match, pooled


class Exposure(unittest.TestCase):
    def test_cardinality_before_distance(self):
        # Greedy assignment would give only one pair.
        x=np.array([[100,4],[106,4],[101,4],[94,4],[106,6]])
        pairs=match(x,np.array([True,True,False,False,False]))
        np.testing.assert_array_equal(pairs,[[0,3],[1,2]])

    def test_cost_calipers_and_no_reuse(self):
        x=np.array([[100,4],[101,4],[102,4],[100,5],[108,4],[100,6]])
        flags=np.array([True,True,False,False,False,False])
        np.testing.assert_array_equal(match(x,flags),[[0,3],[1,2]])
        self.assertEqual(len(match(x[:3],flags[:3])),1)
        self.assertEqual(len(match(x[[0,4,5]],flags[[0,4,5]])),0)
        with self.assertRaises(ValueError):
            match(x,flags.astype(int))

    def test_profile_mask_is_paired_before_averaging(self):
        boot=np.array([[1.,1.],[2.,0.],[0.,2.]])
        x=np.array([100.,1.,2.,np.nan,20.])
        means,keep=pooled([x,x+2],boot)
        np.testing.assert_array_equal(keep,[True,False])
        np.testing.assert_allclose(means[0],[[1,3],[2,4]])
        self.assertTrue(np.isnan(means[2]).all())
        empty,_=pooled([np.full_like(x,np.nan)],boot)
        self.assertTrue(np.isnan(empty).all())
        with self.assertRaises(ValueError):
            pooled([x,np.nan_to_num(x)],boot)

    def test_difference_in_policy_gains(self):
        x=np.array([[[1.,5.,4.,5.],[2.,3.,1.,3.]]])
        np.testing.assert_allclose(differences(x),[[3.,-1.,4.]])
        np.testing.assert_allclose(differences(x[:,::-1]),-differences(x))
        np.testing.assert_allclose(differences(x+np.array([10.,14.,7.,6.])),differences(x))

    def test_tied_coordinates_are_reproducible(self):
        x=np.zeros((6,2),dtype=int)
        flags=np.arange(6)<3
        a=match(x,flags)
        np.testing.assert_array_equal(a,match(x,flags))
        self.assertEqual(len(np.unique(a)),6)
