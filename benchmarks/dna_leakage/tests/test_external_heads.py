import unittest

from external_heads import compare


class Heads(unittest.TestCase):
    def test_comparability(self):
        r=dict(source_val=.8,source_val_null=1.,pass_skill=1,zsv=.8,
               gap=.1,test_gap=.1,val=.7,test=.7)
        self.assertEqual(compare(r,r,r,r)["usable"],1)
        self.assertEqual(compare(r,r,r,dict(r,source_val=.6))["matched"],0)
        self.assertEqual(compare(r,r,dict(r,pass_skill=0),r)["usable"],0)
        self.assertAlmostEqual(compare(dict(r,gap=.3),r,r,r)["interaction_gap"],.2)
