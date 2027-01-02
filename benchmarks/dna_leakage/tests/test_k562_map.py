import importlib.util
import unittest

from k562_map import locate,RC


@unittest.skipUnless(importlib.util.find_spec("ahocorasick_rs"),"optional mapping package")
class Mapping(unittest.TestCase):
    def test_strands(self):
        a=b"A"*90+b"C"*110
        b=b"C"*200
        hits=locate({"a":a,"b":b},[("chr1",a+b),("chr2",a.translate(RC)[::-1])])
        self.assertIn(("chr1",0,"+"),hits["a"])
        self.assertIn(("chr2",0,"-"),hits["a"])
        self.assertGreater(len(hits["b"]),1)
