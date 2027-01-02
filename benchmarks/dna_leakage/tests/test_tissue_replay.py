import unittest

import numpy as np

from tissue_replay import stage_epoch,stats,quarantine


class Replay(unittest.TestCase):
    def test_time(self):
        h=np.zeros((250,4))
        h[0,1]=.011
        self.assertEqual(stage_epoch(h,"matched"),2)
        h[:,1]=.02
        self.assertIsNone(stage_epoch(h,"matched"))

    def test_contamination(self):
        with self.assertRaisesRegex(ValueError,"Old external"):
            quarantine([dict(start=0,block=1,role="zsv",past="1",species="human")])

    def test_predictions(self):
        q=dict(train=[1],zsv=[0],val=[2])
        r=dict(assay="ctcf",gap=0,**{k+s:0 for k in q for s in ("","_null")})
        y=np.zeros((3,8))
        p=y.copy()
        stats(y,p,q,r)
        p[0,4]=.1
        with self.assertRaises(AssertionError):
            stats(y,p,q,r)
