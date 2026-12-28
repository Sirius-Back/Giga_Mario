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

    def test_library_orientations(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from few_labels import target
        with TemporaryDirectory() as d:
            f=Path(d)/"seq.tsv"
            f.write_text("seq\trev\tmean_value\n"+"A"*230+"\t0\t1\n"+"T"*230+"\t0\t1\n")
            y=target(f,hashlib.sha256(f.read_bytes()).hexdigest(),[dict(dna="A"*200)])
            self.assertEqual(list(y),[1.])
