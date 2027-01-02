import unittest

from tandem import mask


class TandemTests(unittest.TestCase):
    def test_runs(self):
        for unit in ["A","ACG","ACGCAT","ACTTGAGC","ACGTAGAAACGC"]:
            n=max(4,(23+len(unit))//len(unit))
            self.assertEqual(mask(unit*n),"N"*(len(unit)*n))
            self.assertEqual(mask(unit*(n-1)),unit*(n-1))
        self.assertEqual(mask("CCG"+"ACGCAT"*6+"TA"),"CCG"+"N"*36+"TA")
