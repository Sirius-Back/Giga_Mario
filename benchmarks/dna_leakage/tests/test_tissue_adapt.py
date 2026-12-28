import unittest

import numpy as np

from tissue_adapt import evaluate


class Specific(unittest.TestCase):
    def test_strata(self):
        y=np.zeros((5,8))
        y[2,0]=1
        y[3,:4]=1
        a,b=evaluate(y,np.zeros_like(y),dict(val=[0],test=[1],zsv=[2,3,4]))
        self.assertEqual((a["one"],a["all"],a["none"]),(.25,1.,0.))
        self.assertEqual((b["all"],b["none_n"]),("",3))
