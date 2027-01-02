import unittest

from tissue_groups import assign


class Matched(unittest.TestCase):
    def test_refuse_fallback(self):
        rr=[dict(role=r,species=s,block=k) for k,r in enumerate(["val","test","source","source","source","reserve","reserve"]) for s in ("human","mouse")]
        g={i:r["block"] for i,r in enumerate(rr)}
        info,tr=assign(rr,g,"human",10)
        self.assertEqual(info["test_kin"],0)
        self.assertEqual(len(tr),5)
        g[10]=0
        self.assertIsNone(assign(rr,g,"human",10)[1])
