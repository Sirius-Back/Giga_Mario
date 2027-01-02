import unittest
from context_contacts import direct,classify


class DirectMatches(unittest.TestCase):
    def test_archive_frequency_and_paths(self):
        seq=["A"*50,"A"*49,"T"*51,"G"*45,"CG"*23]
        counts=direct(seq,[0,1],[2,3,4],41)
        self.assertEqual(counts,{2:2,3:0,4:0})
        self.assertEqual(classify(counts,{2,3}),dict(direct=1,indirect=1,no_history=1,frequent=0))
        self.assertEqual(classify({2:10},{2})["frequent"],1)
        with self.assertRaises(ValueError):
            classify(counts,{3})
