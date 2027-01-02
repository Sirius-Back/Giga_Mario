import unittest

from reference_matrix import absent


class Coverage(unittest.TestCase):
    def test_limit(self):
        self.assertIn("profile",absent("promoters_mouse","atac","bpnet","family"))
        self.assertIn("donor",absent("synthetic","seq2expression","cis_elastic_net","family"))
        self.assertIn("checkpoint",absent("K562","mpra","alphagenome2_fold1","random"))
