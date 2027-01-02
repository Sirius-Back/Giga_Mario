import unittest
from liver_lift import project,reciprocal,orient


class Mapping(unittest.TestCase):
    def test_reverse_half_open(self):
        lines=["chain 1 chr1 1000 + 100 700 chr1 2000 - 200 800 2","600"]
        other=["chain 1 chr1 2000 + 1200 1800 chr1 1000 - 300 900 3","600"]
        qs=[("chr1",100,400),("chr1",400,700),("chr1",700,701)]
        self.assertEqual(reciprocal(qs,lines,other),[("chr1",1500,1800,True),("chr1",1200,1500,True),"unmapped"])
        self.assertEqual(orient("AAC","-",True),"AAC")
        self.assertEqual(orient("AAC","+",True),"GTT")
        self.assertEqual(reciprocal(qs[:1],lines,[]),["nonreciprocal"])

    def test_split_and_ambiguous(self):
        q=[("chr1",20,60)]
        s=["chain 1 chr1 100 + 10 70 chr1 100 + 10 70 1","20 3 3","37"]
        self.assertEqual(project(q,s),["multiple_blocks"])
        self.assertEqual(project(q,["chain 1 chr1 100 + 10 35 chr1 100 + 10 35 1","25"]),["split"])
        with self.assertRaises(ValueError):
            project(q,s[:-1])
