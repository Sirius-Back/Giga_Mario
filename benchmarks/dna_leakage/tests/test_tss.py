import unittest

import numpy as np

from expression import gram


class Promoters(unittest.TestCase):
    def test_feature_locality(self):
        dna = ["AAC"*100,"TAG"*100,"ATC"*100]
        for g,q in zip(gram(dna,None),gram(dna[:2],None)):
            np.testing.assert_allclose(g[:2,:2],q)
            np.testing.assert_allclose(g.diagonal(),np.ones(3))
            self.assertGreater(np.linalg.eigvalsh(g).min(),-1e-8)

    def test_no_missing_bases(self):
        with self.assertRaises(ValueError):
            gram(["N"*300],None)
