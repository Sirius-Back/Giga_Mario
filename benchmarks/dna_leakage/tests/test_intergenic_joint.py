import unittest

from intergenic_joint import joint


class JointIsolation(unittest.TestCase):
    def test_links_through_different_assemblies(self):
        chains={1:10,2:20,3:20,4:40,5:50}
        groups={1:(7,8),2:(9,7),3:(11,12),4:(12,13),5:(15,15)}
        for side in ("chain","human","mouse"):
            _,info=joint(chains,groups,side)
            self.assertEqual(info["components"],4)
            self.assertEqual(info["best_small"],2)
        labels,info=joint(chains,groups,"both")
        self.assertEqual(info["components"],2)
        self.assertEqual(info["bridging"],2)
        self.assertEqual(info["largest_chains"],3)
        self.assertEqual(info["largest"],4)
        self.assertEqual(info["best_small"],1)
        self.assertEqual(labels,{1:10,2:10,3:10,4:10,5:50})

    def test_single_assembly_links(self):
        chains={1:1,2:2,3:3}
        groups={1:(1,9),2:(1,8),3:(1,7)}
        self.assertEqual(joint(chains,groups,"mouse")[1]["largest"],1)
        self.assertEqual(joint(chains,groups,"human")[1]["best_small"],0)
        self.assertEqual(joint(chains,groups,"both")[1]["bridging"],1)

    def test_reject_partial_universe(self):
        with self.assertRaises(ValueError):
            joint({1:2},{1:(1,2),3:(4,5)},"both")
