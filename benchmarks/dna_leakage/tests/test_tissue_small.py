import unittest

from tissue_small import screen


class Reduced(unittest.TestCase):
    def test_capacity(self):
        rows=[dict(species=s,role=r,block=b) for s,r,b in [
            ("a","source",1),("a","reserve",2),("a","test",3),
            ("b","test",3),("a","support",4),("a","zsv",5)]]
        g={i:r["block"] for i,r in enumerate(rows[:4])}
        a,tr=screen(rows,"a",g,9,2)
        b,tr2=screen(rows,"a",g,9,3)
        self.assertEqual((a["test_kin"],a["status"],b["status"]),(0,"ok","short"))
        self.assertEqual(tr,tr2)
        self.assertEqual(set(tr),{0,1})
