import unittest

from tissue_pool import design,eligible,kin


class Pool(unittest.TestCase):
    def test_isolation(self):
        rows=[dict(block=i,mgi=i,species=s,chrom="chr1" if i==0 else "chr2",role=a)
              for i,a in enumerate(["source","reserve","source","val","test","zsv","support"])
              for s in ("human","mouse")]
        q=design(rows,"human",5,1)
        self.assertEqual(list(q["chrom"]),[0])
        self.assertFalse(set(q["source_val"])&set(q["pool"]))
        self.assertEqual(kin(rows,q,q["pool"],"test"),1)
        tr=eligible(q,{i:r["mgi"] for i,r in enumerate(rows)})
        self.assertEqual(len(tr),1)
        self.assertEqual(kin(rows,q,tr,"test"),0)
        self.assertFalse({0,10,12}&set(q["pool"]))
