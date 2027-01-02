import unittest

from tissue_reallocate import sample


class Orders(unittest.TestCase):
    def test_matched_order(self):
        g=dict(pool=list(range(10)),family=list(range(8)),hf_w7_t25=list(range(2,10)))
        a,b=dict(sample(g,10,8)).values()
        self.assertEqual([x for x in a if x in b],[x for x in b if x in a])
        self.assertEqual(dict(sample(g,10,4))["family"],a[:4])
        with self.assertRaises(ValueError):
            list(sample(g,10,9))
