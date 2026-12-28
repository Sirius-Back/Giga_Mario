import unittest

from k562_assays import overlap


class Intervals(unittest.TestCase):
    def test_half_open(self):
        old={"chr1":([200,250],[510,510])}
        self.assertFalse(overlap(old,"chr1",0))
        self.assertTrue(overlap(old,"chr1",1))
        self.assertTrue(overlap(old,"chr1",509))
        self.assertFalse(overlap(old,"chr1",510))
