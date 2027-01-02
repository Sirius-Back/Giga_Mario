import unittest

from tissue_panels import blocks


class Blocks(unittest.TestCase):
    def test_links(self):
        def item(i,x,s,g):
            return dict(mgi=i,start=x,dna=s,species="mouse",chrom="chr1",family=g)
        rows=[item("1",0,"A"*300,"a"),item("2",1299,"C"*300,"b"),
              item("3",2599,"T"*300,"c"),item("4",4000,"AC"*150,"c"),
              item("5",5300,"CT"*150,"d")]
        uf=blocks(rows)
        self.assertEqual(uf.find("4"),uf.find("2"))
        self.assertNotEqual(uf.find("4"),uf.find("5"))
