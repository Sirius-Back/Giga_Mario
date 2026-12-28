import unittest

from expanded import primary


class FlyTests(unittest.TestCase):
    def test_labels(self):
        sp="drosophila_melanogaster"
        valid="primary_assembly:BDGP6.46:2L:100:250:-1"
        self.assertTrue(primary(sp,valid))
        self.assertFalse(primary(sp,valid.replace("2L","Un")))
        self.assertFalse(primary(sp,valid.replace("6.46","6.45")))
        self.assertTrue(primary("caenorhabditis_elegans","chromosome:WBcel235:III:1:100:1"))
