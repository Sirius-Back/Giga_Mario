import unittest
import numpy as np
from challenge import ridge_predict


class TestKernel(unittest.TestCase):
    def test_query_labels_are_hidden(self):
        sim=np.array([[100,30,90],[30,100,30],[90,30,100]])
        y=np.array([[1,0],[0,1],[0,1]])
        p,c = ridge_predict(sim,[0,1],y)
        y[2] = 1-y[2]
        q,d = ridge_predict(sim,[0,1],y)
        np.testing.assert_array_equal(p,q)
        np.testing.assert_array_equal(c,d)
        np.testing.assert_array_equal(p[2],y[0])
