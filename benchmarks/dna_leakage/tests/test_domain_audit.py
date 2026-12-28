import unittest

from domain_audit import pieces


class Decomposition(unittest.TestCase):
    def test_domain_only(self):
        self.assertEqual(pieces(2,1,2,1,1),dict(domain=1,sample=0,val_memory=0,external_memory=0))

    def test_optimism_and_error(self):
        p=pieces(3,1,2,2,2)
        self.assertEqual(p["val_memory"],1)
        self.assertEqual(p["external_memory"],1)
        self.assertEqual(sum(p.values()),2)
