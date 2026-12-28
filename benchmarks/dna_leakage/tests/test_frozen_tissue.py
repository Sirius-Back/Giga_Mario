import unittest

from frozen_tissue import nt_tokens,source_order


class Encoded(unittest.TestCase):
    def test_strict_vocab(self):
        v={"<cls>":3,"AAAAAA":6}
        self.assertEqual(nt_tokens("A"*300,v),[3]+[6]*50)
        with self.assertRaises(ValueError):
            nt_tokens("N"*300,v)

    def test_order(self):
        g=dict(pool=range(650),naive=range(650),family=range(630),hf_w7_t25=range(630))
        a=list(source_order(g,155400))
        self.assertEqual(len(a[0][1]),550)
        self.assertEqual(list(a[1][1]),list(a[2][1]))
