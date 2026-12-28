import unittest

import numpy as np

from rna_graph import annotation, features, mutual


class Graph(unittest.TestCase):
    def test_species_aware_unmatched(self):
        a,b,c = ("1","x"),("2","x"),("3","x")
        g = annotation([a,b,c,c,("1","z")],{a:"a",b:"a",c:"a"})
        self.assertEqual(g[0],g[1])
        self.assertEqual(len(set(g.values())),4)

    def test_mutual(self):
        a = np.array([[1.,.8,.7],[.8,1.,.6],[.7,.6,1.]])
        self.assertEqual(mutual(a),{0:0,1:0,2:2})
        self.assertEqual(mutual(np.eye(2)),{0:0,1:1})

    def test_kmers(self):
        a = features(["ATGC"*75,"A"*300])
        self.assertEqual(a.shape,(2,256))
        np.testing.assert_allclose(a@a.T,np.eye(2))
