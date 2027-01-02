import unittest

import numpy as np

from tissue_diagnostic import auc,diagnostic


class Diagnostic(unittest.TestCase):
    def test_ties(self):
        y=np.array([0,1,1])
        self.assertEqual(auc(y,np.array([0.,0.,1.])),.75)
        self.assertEqual(auc(y+1,y),"")
        d=diagnostic(y,np.ones(3)/3,1/3)
        self.assertAlmostEqual(d["shape"],0)
        self.assertAlmostEqual(d["bias2"],1/9)
        self.assertAlmostEqual(d["null"],d["brier"])
