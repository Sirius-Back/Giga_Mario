import unittest

from intergenic_liver import regroup


def row(i,x,y,local=None,coarse=None,ok=True,use=True):
    return dict(pair=i,local=i if local is None else local,coarse=i if coarse is None else coarse,
                keep=1,keep_coarse=int(use),human_chrom="chr1",mouse_chrom="chr1",
                human_pos=x,mouse_pos=y,human_status="identical",mouse_status="identical" if ok else "changed")


class LiverCoverage(unittest.TestCase):
    def test_projected_overlap_propagates_through_previous_group(self):
        data=[row(0,0,500,ok=False),row(1,299,1500),row(2,3500,3500,local=1),row(3,3800,3800)]
        result=regroup(data,300,False)
        self.assertEqual((result["both"],result["retained"],result["groups"]),(3,1,1))
        self.assertEqual([r["local_pass"] for r in data],[0,0,0,1])

    def test_missing_placement_and_coarse_quarantine(self):
        data=[row(0,0,"",ok=False),row(1,300,600,coarse=0),row(2,600,900,use=False)]
        self.assertEqual(regroup(data,300,False)["retained"],2)
        out=regroup(data,300,True)
        self.assertEqual((out["pairs"],out["both"],out["retained"]),(2,1,0))
        self.assertEqual([r["coarse_pass"] for r in data],[0,0,0])

    def test_links_on_either_genome(self):
        data=[row(0,0,500),row(1,300,750),row(2,550,3000)]
        out=regroup(data,300,False)
        self.assertEqual((out["groups"],out["largest"]),(1,3))
        self.assertEqual([r["local_joint"] for r in data],[0,0,0])
