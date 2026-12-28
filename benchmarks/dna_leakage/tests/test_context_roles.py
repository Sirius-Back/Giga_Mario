import unittest
from context_roles import connect,initial,rebuild,region
from windows import Components


class ContextRoles(unittest.TestCase):
    def test_strand_and_bounds(self):
        self.assertEqual(region("A"*600,0,"-",300),("resolved","T"*300))
        self.assertEqual(region("C"*600,0,"+",302),("bounds",""))
        self.assertEqual(region("N"+"C"*599,0,"+",300)[0],"ambiguous")

    def test_transitive_exact_and_reverse(self):
        uf=Components(range(4))
        connect(uf,{0:"T"*41,1:"A"*41+"G"*41,2:"C"*41,3:"A"*41},{3})
        self.assertEqual([uf.find(i) for i in range(4)],[0,0,0,3])

    def test_policy(self):
        rows=[dict(start=x,species="s",chrom="chr1",family=i+1,mgi="",block=i+1)
              for i,x in enumerate((0,100,150,300,400,500,700,800,900,1000))]
        uf=initial(rows,100)
        self.assertEqual(uf.find(1),uf.find(2))
        self.assertNotEqual(uf.find(0),uf.find(1))
        uf.link(4,8)
        uf.link(0,5)
        g=dict(source_val=[0],val=[1],test=[2,3],pool=[4,5,6,7],zsv=[8,9])
        k,h=rebuild(uf,{7},g,8)
        self.assertEqual(h,{8})
        self.assertEqual(k,dict(source_val=[0],val=[],test=[3],zsv=[9],pool=[6]))
