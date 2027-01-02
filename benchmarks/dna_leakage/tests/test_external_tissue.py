import unittest

from external_tissue import nearby,partition


class External(unittest.TestCase):
    def test_distance(self):
        self.assertTrue(nearby([2],1301))
        self.assertFalse(nearby([2],1302))

    def test_transitive(self):
        rows=[dict(species="human",chrom="chr1",family=i,mgi="",start=x,dna=c*45)
              for i,x,c in [(1,3,"A"),(2,1200,"C"),(3,3000,"C")]]
        uf,bad=partition(rows,[("mouse","chr3",8,"T"*45,None,None)])
        self.assertIn(uf.find(3),bad)
