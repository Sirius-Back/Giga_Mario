import unittest

from clade_chrom import chromosome


class Arms(unittest.TestCase):
    def test_merge(self):
        def fly(c):
            return chromosome(("drosophila_melanogaster","BDGP6.46",c))
        self.assertEqual(fly("2L"),fly("2R"))
        self.assertEqual(fly("3L"),fly("3R"))
        self.assertNotEqual(fly("2L"),fly("3L"))
        self.assertNotEqual(fly("X"),chromosome(("caenorhabditis_elegans","WBcel235","X")))
