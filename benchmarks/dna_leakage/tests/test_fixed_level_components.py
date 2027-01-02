import unittest

import numpy as np

from fixed_level_components import components, gaps


class LevelComponents(unittest.TestCase):
    def test_isolate_terms(self):
        y=np.array([-1.,1.])
        for p,terms in ((y+2,(4,0,0)),(y*3,(0,4,0)),(-y,(0,0,4)),(y*0,(0,1,0))):
            a=components(y,p,0)
            self.assertEqual((a["bias2"],a["scale2"],a["association"]),terms)

    def test_equal_means_do_not_imply_equal_loss(self):
        y=np.array([0.,2.])
        a=components(y,y[::-1],1.)
        self.assertEqual(a["mean_error"],0)
        self.assertEqual(a["loss"],4)
        self.assertEqual(a["null"],1)

    def test_gap_cancellation_and_reverse(self):
        y=np.array([-1.,1.])
        d=gaps(dict(zsv=components(y,y+1,0),val=components(y,-y,0),test=components(y,0*y,0)))
        self.assertEqual(d["gap_loss"],-3)
        self.assertEqual(d["gap_bias2"],1)
        self.assertEqual(d["gap_association"],-4)
        self.assertEqual(d["absolute_gap"],3)
        self.assertEqual(d["absolute_test_gap"],0)

    def test_bad_values(self):
        with self.assertRaises(ValueError):
            components([0.,1.],[1.,np.nan],0)
