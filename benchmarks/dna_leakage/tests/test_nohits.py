import unittest

from external_nohits import exclude


class NoHits(unittest.TestCase):
    def test_family(self):
        rows=[{"block":k} for k in (3,1,1)]
        dropped=exclude(rows,["e2 s41 81"])
        self.assertEqual([i for i,r in enumerate(rows) if r["block"] not in dropped],[0])
        with self.assertRaises(ValueError):
            exclude(rows,["e3 s1 91"])
