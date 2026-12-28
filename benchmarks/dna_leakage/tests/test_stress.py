import unittest
import numpy as np
from stress import draw, graph_groups


class Stress(unittest.TestCase):
    def test_equal_families(self):
        x,y,g = draw(401,.25,100)
        self.assertTrue(np.all(np.bincount(g)==2))
        for i in range(100):
            a,b=np.flatnonzero(g==i)
            self.assertTrue((x[a]!=x[b]).any())
            np.testing.assert_array_equal(y[a],y[b])

    def test_transitive(self):
        d = np.array([[100,65,21],[65,100,60],[21,60,100]])
        self.assertEqual(len(set(graph_groups(d,60).values())),1)
        self.assertEqual(len(set(graph_groups(d,61).values())),2)
