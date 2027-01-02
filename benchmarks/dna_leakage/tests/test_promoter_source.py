import unittest

from promoter_source import bounds


class Coordinates(unittest.TestCase):
    def test_tss(self):
        for strand in ("1","-1"):
            a,b=bounds(501,1000,strand)
            indices=list(range(a,b))[::int(strand)]
            self.assertEqual(len(indices),300)
            self.assertEqual(indices[200],500 if strand=="1" else 999)
