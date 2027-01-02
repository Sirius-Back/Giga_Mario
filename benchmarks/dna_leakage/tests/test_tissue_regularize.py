import unittest

import numpy as np

from tissue_regularize import choose


class Stop(unittest.TestCase):
    def test_select(self):
        y=np.zeros((4,8))
        hist=np.zeros((3,4,8))
        hist[0,0]=1
        hist[1:,1]=1
        q=dict(source_val=[0],val=[1],test=[2],zsv=[3])
        self.assertEqual(choose(hist,q,y,"source_val"),1)
        self.assertEqual(choose(hist,q,y,"val"),0)
        self.assertEqual(choose(hist,q,y,"fixed"),2)
        with self.assertRaises(ValueError):
            choose(hist,q,y,"zsv")
        y[2:]=1
        self.assertEqual(choose(hist,q,y,"source_val"),1)
