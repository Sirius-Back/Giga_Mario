import unittest

import numpy as np

from few_labels import calibrate,trial


class Calibration(unittest.TestCase):
    def test_recover_offset(self):
        p=np.arange(20.)
        y=p+5
        y[4:]=np.nan
        np.testing.assert_array_equal(calibrate(p,y,[]),p)
        np.testing.assert_array_equal(calibrate(p,y,np.arange(4)),p+5)

    def test_common_support_and_shortfalls(self):
        p=np.arange(20.)
        role=np.array(["train"]*16+["val","test","zsv","zsv"])
        alt=role.copy()
        alt[[0,16]]=alt[[16,0]]
        rr=list(trial(p+5,{"a":(p,role),"b":(p,alt)},0))
        self.assertEqual(len(rr),42)
        self.assertTrue(all(r["pool"]==15 and r["zsv"]==(0 if r["support"] else 25) for r in rr))
