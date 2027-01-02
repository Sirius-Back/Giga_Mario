import unittest

from mixed_graph import CASES,pairs,sample


class MixedTests(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(pairs([1,1,1,2],[0,0,1,1]),dict(correct=1,missed=2,spurious=1,truth=3,unrelated=3))

    def test_panel(self):
        for case in CASES:
            dna,fam,y,dev = sample(case,12,20)
            self.assertEqual(len(fam),len(dna))
            self.assertEqual(len(y),len(fam))
            self.assertEqual(set(fam[dev]),set(range(16)))
            self.assertEqual(len(dev)*5,len(fam)*4)
            self.assertEqual(sample(case,12,20)[0],dna)
