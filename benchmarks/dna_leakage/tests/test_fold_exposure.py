import unittest
from fold_exposure import block_anchors,hit,status,HALF,SCORE,SHIFT,QUERY


class Exposure(unittest.TestCase):
    def test_half_open(self):
        self.assertFalse(hit([10],12,2))
        self.assertFalse(hit([10],8,2))
        self.assertTrue(hit([10],11,2))
        self.assertFalse(hit([],8,1))

    def test_shift_and_full_target(self):
        x=4*HALF
        track=dict(train=[x-2*HALF],test=[x],kept_val=[])
        a=status(x,track,x*2,[],[])
        self.assertEqual((a["test_kept"],a["train_buffer_clear"]),(1,0))
        track["train"]=[x-2*HALF-SHIFT]
        a=status(x+SCORE-QUERY,track,x*2,[],[])
        self.assertEqual(a["history_clear_anchor"],x)
        self.assertEqual(status(x+SCORE-QUERY+1,track,x*2,[],[])["test_target"],0)

    def test_preserve_alternative_and_report_history(self):
        x=4*HALF
        track=dict(train=[],test=[x,x+100],kept_val=[x-2*HALF+10])
        a=status(x,track,x*2,[x+200],[])
        self.assertEqual(a["in_bounds_anchor"],x+100)
        self.assertEqual(a["ordinary_clear"],1)
        self.assertEqual(a["history_clear"],0)
        self.assertEqual(a["history_clear_anchor"],"")
        self.assertEqual(status(x,track,x+HALF,[],[])["in_bounds"],0)

    def test_transitive_windows(self):
        rows=[dict(target="human",chrom="chr1",role=role,index=i,in_bounds=1,in_bounds_anchor=x)
              for i,(role,x) in enumerate([("test",HALF),("test",2*HALF),("val",3*HALF),("zsv",5*HALF)])]
        block_anchors(rows)
        self.assertEqual([r["isolated"] for r in rows],[0,0,0,1])
        self.assertEqual([r["context_block"] for r in rows],[0,0,0,1])
