import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from adult_coordinates import index,translate,reciprocal,write_intervals


class Lift(unittest.TestCase):
    def make(self,strand="+"):
        return ["chain 1 chr1 100 + 10 30 chr1 120 "+strand+" 20 40 1","20"]

    def test_roundtrip(self):
        fw=index(self.make())
        rv=index(["chain 1 chr1 120 + 20 40 chr1 100 + 10 30 1","20"])
        self.assertEqual(reciprocal(fw,rv,("chr1",10,30)),("retained",("chr1",20,40)))
        self.assertIsNone(translate(fw,("chr1",9,11)))
        self.assertIsNone(translate(fw,("chr1",30,31)))

    def test_reverse(self):
        fw=index(self.make("-"))
        rv=index(["chain 1 chr1 120 + 80 100 chr1 100 - 70 90 2","20"])
        self.assertEqual(reciprocal(fw,rv,("chr1",11,14)),("retained",("chr1",96,99)))
        self.assertEqual(reciprocal(fw,fw,("chr1",11,14))[0],"reverse")

    def test_conflict(self):
        self.assertIsNone(translate(index(self.make()*2),("chr1",10,11)))
        with self.assertRaises(ValueError):
            index(self.make()[:1])

    def test_line_endings(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"out"
            write_intervals(f,[(1,"chr1",10,20)])
            self.assertEqual(f.read_bytes(),b"index\tchrom\tstart\tend\n1\tchr1\t10\t20\n")
