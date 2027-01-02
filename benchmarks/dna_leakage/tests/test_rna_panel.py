import tempfile
import unittest
from pathlib import Path
import zipfile

from rna_panel import human, parse, TISSUES


class Panel(unittest.TestCase):
    def test_bad_values(self):
        for x in ("nan","inf","-0.1"):
            with self.assertRaises(ValueError):
                parse(x)

    def test_complete_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"sample.tsv.zip"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr(p.stem,"Gene\tTissue\tTPM\nB\tlung\t0\n"+"".join(
                    f"A\t{t}\t1\n" for t in reversed(TISSUES)))
            self.assertEqual(human(p), {"A":[1.]*8})
