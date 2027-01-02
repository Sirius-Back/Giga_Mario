import unittest

from edge_audit import audit, edges


class Audit(unittest.TestCase):
    def test_strands_ties_and_singletons(self):
        hits = edges([("s0", "s1_Reversed", "20"), ("s1", "s0", "14"),
                      ("s2", "s2", "100"), ("s1", "s2", "15")], 4)
        self.assertEqual(len(hits), 2)
        fam = ["a","a","b","b"]
        self.assertEqual(audit(hits, fam, 15)[1], dict(edges=2,cross=1,largest=3,groups=2))
        self.assertEqual(audit(hits, fam, 20)[1], dict(edges=1,cross=0,largest=2,groups=3))
