import unittest

import numpy as np

from balance import choose,features


class BalanceTests(unittest.TestCase):
    def test_select(self):
        group = [0]*257+list(range(1,62))
        x = features(["ACTG"*75,"CG"*150]*159,np.arange(318)%2)
        a,b = choose(group,x,1459)
        self.assertLessEqual(b[0],a[0])
        for _,q in (a,b):
            self.assertTrue(all(q[:257]=="train"))
            self.assertEqual(len(set(zip(group,q))),62)
            self.assertTrue(29<=sum(q=="val")<=34)
            self.assertTrue(29<=sum(q=="test")<=34)
        np.testing.assert_array_equal(b[1],choose(group,x,1459)[1][1])
        with self.assertRaises(ValueError):
            choose([0]*318,x,1459)
