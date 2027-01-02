import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import zsv


class Publication(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)
        self.rows=[dict(order=1,result=0.25)]

    def test_untracked_archive_leaves_no_table(self):
        with patch.object(zsv,"__file__",str(self.out/"zsv.py")):
            with self.assertRaisesRegex(RuntimeError,"Git checkout"):
                zsv.save(self.out,self.rows)
        self.assertEqual(list(self.out.iterdir()),[])

    def test_invalid_metadata_or_rows_leave_no_result(self):
        with patch.object(zsv,"source_revision",return_value="fixture"):
            with self.assertRaises(TypeError):
                zsv.save(self.out,self.rows,bad=object())
            with self.assertRaises(ValueError):
                zsv.save(self.out,self.rows+[dict(unregistered=1)])
        self.assertEqual(list(self.out.iterdir()),[])

    def test_failed_manifest_publish_preserves_other_writer(self):
        real=os.link
        def race(a,b):
            if b.name=="manifest.json":
                b.write_text("someone else")
            real(a,b)
        with patch.object(zsv,"source_revision",return_value="fixture"),patch.object(os,"link",side_effect=race):
            with self.assertRaises(FileExistsError):
                zsv.save(self.out,self.rows)
        self.assertFalse((self.out/"scores.tsv").exists())
        self.assertEqual((self.out/"manifest.json").read_text(),"someone else")

    def test_failed_score_publish_does_not_remove_other_writer(self):
        real=os.link
        def race(a,b):
            b.write_text("existing")
            real(a,b)
        with patch.object(zsv,"source_revision",return_value="fixture"),patch.object(os,"link",side_effect=race):
            with self.assertRaises(FileExistsError):
                zsv.save(self.out,self.rows)
        self.assertEqual((self.out/"scores.tsv").read_text(),"existing")
        self.assertFalse((self.out/"manifest.json").exists())

    def test_replay_and_refuse_overwrite(self):
        with patch.object(zsv,"source_revision",return_value="fixture"):
            zsv.save(self.out,self.rows,stage="test")
            with self.assertRaises(FileExistsError):
                zsv.save(self.out,[dict(order=2,result=1)])
        p=self.out/"scores.tsv"
        self.assertEqual(p.read_bytes(),b"order\tresult\n1\t0.25\n")
        m=json.loads((self.out/"manifest.json").read_text())
        self.assertEqual(m["scores_sha256"],hashlib.sha256(p.read_bytes()).hexdigest())
        self.assertEqual((m["stage"],m["commit"]),("test","fixture"))
