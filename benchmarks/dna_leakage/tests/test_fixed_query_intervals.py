import unittest

import numpy as np

from fixed_query_intervals import ARMS, DRAWS, EVALUATION, sample_queries, summary


def panel():
    a=np.ones(DRAWS+1)
    return {k:(a.copy(),a.copy(),2,2) for k in EVALUATION}


class FixedIntervals(unittest.TestCase):
    def setUp(self):
        self.gate=dict(zsv=0,gap=0,test_gap=0,absolute_gap=0,absolute_test_gap=0,eligible=1,gain=0)

    def test_external_strength_does_not_screen(self):
        pair=panel(),panel()
        pair[1]["zsv"][1][:]=-5
        a=summary(pair,self.gate)
        self.assertEqual((a["strong"],a["eligible"]),(1,1))
        pair[0]["test"][1][50:300]=0
        b=summary(pair,self.gate)
        self.assertEqual((b["strong"],b["eligible"]),(0,1))

    def test_mismatch_and_coverage(self):
        pair=panel(),panel()
        pair[0]["zsv"][0][0]=0
        with self.assertRaises(ValueError):
            summary(pair,self.gate)
        pair[0]["zsv"][0][0]=1
        pair[1]["val"][1][20]=np.nan
        with self.assertRaises(ValueError):
            summary(pair,self.gate)

    def test_reject_cross_role_and_changed_order(self):
        queries={a:{k:np.arange(2*i,2*i+2) for i,k in enumerate(EVALUATION)} for a in ARMS}
        x=sample_queries(np.arange(6),queries,"mouse")
        self.assertEqual(x["val"][0].shape,(DRAWS+1,2))
        with self.assertRaises(ValueError):
            sample_queries(np.array([0,1,1,3,4,5]),queries,"mouse")
        queries["family"]["val"]=np.array([1,0])
        with self.assertRaises(AssertionError):
            sample_queries(np.arange(6),queries,"mouse")
