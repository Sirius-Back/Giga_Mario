import unittest

import numpy as np

from nt_transfer import HEAD, ORIGINS, allocation, epoch_order
from nt_common import common_epoch, diagnostic


class SourceStopping(unittest.TestCase):
    def test_pilot_and_resampling_schedule(self):
        self.assertEqual(allocation(0),(ORIGINS,HEAD))
        self.assertEqual(allocation(20),(("pretrained",),156800))
        self.assertEqual(allocation(218),(("pretrained",),156998))
        for bad in (-1,1,19,219):
            with self.assertRaises(ValueError):
                allocation(bad)
        np.testing.assert_array_equal(epoch_order(550,20),epoch_order(550,20,15520))
        self.assertFalse(np.array_equal(epoch_order(550,20),epoch_order(550,20,156800)))

    def test_equal_source_weights_and_earliest_tie(self):
        values=((.0,.25,.25),(.5,.25,.25),(.75,.25,.25),(.75,.25,.25))
        curves=[[dict(epoch=i,source_val=x,zsv=3-i,test=i) for i,x in enumerate(v,1)] for v in values]
        self.assertEqual(common_epoch(curves,3),2)
        for curve in curves:
            curve.reverse()
            for r in curve:
                r["zsv"]=r["epoch"]
        self.assertEqual(common_epoch(curves[::-1],3),2)
        for bad in (curves[:3],[*curves[:3],curves[3][:-1]]):
            with self.assertRaises(ValueError):
                common_epoch(bad,3)
        curves[0][0]["source_val"]=np.nan
        with self.assertRaises(ValueError):
            common_epoch(curves,3)

    def test_distinguish_validation_and_external_skill(self):
        row=dict(epoch=3,assay="atac",pass_skill=0,gap=.125,test_gap=.125)
        for k in ("train","source_val","val","test","zsv"):
            row.update({k:.25,k+"_null":.3,k+"_auc":.65})
        row["zsv"]=.375
        self.assertEqual(diagnostic(row)["vt"],1)
        with self.assertRaises(ValueError):
            diagnostic(dict(row,pass_skill=1))
