import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.pipeline.train import materialize_tiny_split


class TinyLinks(unittest.TestCase):
    def exercise(self, deny):
        with TemporaryDirectory() as work:
            src = Path(work) / "inputs"
            for part in ("TRAIN", "VAL", "TEST"):
                for kind in ("FASTA", "PREDICT"):
                    folder = src / kind / part
                    folder.mkdir(parents=True)
                    (folder / "1.ext").write_text("1" if kind == "PREDICT" else "ACGT")
                (folder / "predict.csv").write_text("id|predict_var1\n1|1\n")
            with patch("os.link", side_effect=OSError(errno.EXDEV, "cross-device")), \
                 patch("os.symlink", wraps=os.symlink, side_effect=PermissionError if deny else None):
                dest = materialize_tiny_split(src, outdir=Path(work)/"tiny",
                                             counts={"train":1,"test":1,"val":1})
            for f in src.rglob("*.ext"):
                out = dest / f.relative_to(src)
                self.assertEqual(f.read_bytes(), out.read_bytes())
                self.assertEqual(os.path.samefile(f, out), not deny)

    @unittest.skipIf(os.name == "nt", "Symlink permission depends on Windows developer mode")
    def test_cross_device(self):
        self.exercise(False)

    def test_copy_if_links_forbidden(self):
        self.exercise(True)
