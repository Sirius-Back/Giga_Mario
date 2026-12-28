import unittest

from external_head_boot import paired


class Paired(unittest.TestCase):
    def test_seed(self):
        item=dict(draw=0,source="mouse",seed=156800,source_val=.1,source_val_null=.2,
                  zsv=.10,gap=-.02,test_gap=.01,val=.12,test=.09,pass_skill=1)
        block={(a,m,h):dict(item) for a in ("atac","ctcf") for h in (a,"shared")
               for m in ("family","naive","hf_w7_t25")}
        rows=paired(block,0)
        self.assertEqual(len(rows),4)
        self.assertTrue(all(r["usable"] and r["interaction_gap"]==0 for r in rows))
        block["ctcf","family","shared"]["seed"]=0
        with self.assertRaises(ValueError):
            paired(block,0)
