import unittest

from tissue_data import overlap


class Boundaries(unittest.TestCase):
    def test_half_open(self):
        index={"chr1":([20,30],[50,50])}
        self.assertEqual(overlap(index,"chr1",0,20),0)
        self.assertEqual(overlap(index,"chr1",49,51),1)
        self.assertEqual(overlap(index,"chr1",50,60),0)
        self.assertEqual(overlap(index,"chrX",0,70),0)
