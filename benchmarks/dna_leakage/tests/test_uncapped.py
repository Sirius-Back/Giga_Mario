from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from uncapped import hits


class Saturation(unittest.TestCase):
    def test_strands(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"hits.tsv"
            p.write_text("s0 s1 44\ns0 s1_Reversed 45\ns0 s1 49\ns1 s0 12\n")
            n,h=hits(p)
            self.assertEqual(n,{0:3,1:1})
            self.assertEqual(h[0],{1})
            self.assertFalse(h[1])
