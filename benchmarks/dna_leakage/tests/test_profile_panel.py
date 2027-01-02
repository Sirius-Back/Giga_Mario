import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from profile_panel import COHORT,EXTERNAL,DEFINITION,aggregate,check_record,roster,sha


class ProfilePanel(unittest.TestCase):
    def test_equal_weight_depth_and_empty_windows(self):
        x=np.zeros((2,2,300,2),np.int32)
        x[0,0,9,0]=1
        x[1,0,10,1]=2
        y,p,n=aggregate(x,[1000000,2000000])
        np.testing.assert_allclose(y,[np.log(2),0])
        np.testing.assert_array_equal(n,[3,0])
        self.assertEqual(p[0,0],.5)
        self.assertEqual(p[0,3],.5)
        self.assertFalse(p[1].any())
        for dep in ([1,0],[1,np.nan],[1]):
            with self.assertRaises(ValueError):
                aggregate(x,dep)

    def test_invariant_to_library_scaling(self):
        x=np.zeros((1,2,300,2),np.int32)
        x[0,0,299,1]=4
        x[0,1,7,0]=2
        a,b,c=aggregate(x,[500])
        y,p,n=aggregate(5*x,[2500])
        np.testing.assert_allclose(a,y)
        np.testing.assert_allclose(b,p)
        np.testing.assert_array_equal(5*c,n)
        self.assertEqual(p[0,-1],1.)
        with self.assertRaises(ValueError):
            aggregate(-x,[500])

    def test_detect_mismatched_ids_source_and_payload(self):
        row=roster()[0]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            x=np.zeros((2,300,2),np.int32)
            x[0,12,1]=4
            np.savez(root/"profiles.npz",ids=[0,5],counts=x)
            s=root/"scores.tsv"
            digest=sha(root/"profiles.npz")
            s.write_text("file\tmapped\twindows\tnonzero\tends\tsha\n"+row["file"]+
                         "\t500\t2\t1\t4\t"+digest+"\n")
            meta=dict(source=row,cohort=COHORT,external=EXTERNAL,definition=DEFINITION,
                      scores_sha256=hashlib.sha256(s.read_bytes()).hexdigest())
            (root/"manifest.json").write_text(json.dumps(meta))
            info,y=check_record(root,row,[0,5])
            np.testing.assert_array_equal(x,y)
            with self.assertRaises(ValueError):
                check_record(root,row,[5,0])
            with self.assertRaises(ValueError):
                check_record(root,dict(row,rep="99"),[0,5])
            (root/"profiles.npz").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError,"checksum"):
                check_record(root,row,[0,5])

    def test_locked_roster(self):
        rows=roster()
        self.assertEqual(len(rows),28)
        with tempfile.TemporaryDirectory() as d:
            lock=Path(d)/"lock.tsv"
            rows[1]["file"]=rows[0]["file"]
            with lock.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t")
                w.writeheader()
                w.writerows(rows)
            with self.assertRaises(ValueError):
                roster(lock)
