import unittest

from fixed_draw_audit import EPOCHS, contrasts, quartet
from quantitative_contrasts import METRICS


def example():
    return [dict({k:float(v) for k in METRICS},val_n=7,test_n=7,zsv_n=8,available=1,
                 vt=1,pass_skill=1,selection_skill=s)
            for v,s in zip((6,2,4,3),(.11,.12,.19,.20))]


class FixedDraw(unittest.TestCase):
    def test_axes_and_interaction_once(self):
        rows=list(contrasts(example(),"atac"))
        self.assertEqual(len(rows),5)
        self.assertEqual([x["delta_zsv"] for x in rows],[4,1,2,-1,3])
        self.assertEqual([x["full_output_matched"] for x in rows],[1,1,0,0,0])
        self.assertEqual(rows[-1]["attenuation_zsv"],3)
        self.assertEqual(sum(r["all_matched"] for r in rows),0)

    def test_ordinary_queries_remain_paired(self):
        group=example()
        group[2]["test_n"]=8
        with self.assertRaises(ValueError):
            list(contrasts(group,"atac"))

    def test_source_only_choice(self):
        h=[[dict(epoch=i,source_val=abs(i-j),zsv=20-i) for i in range(1,EPOCHS+1)] for j in (1,2,3,4)]
        d=quartet(h)
        self.assertEqual([x["epoch"] for x in d["selected"]],[1,2,3,4])
        self.assertEqual([x["epoch"] for x in d["common"]],[2]*4)
        self.assertEqual([x["epoch"] for x in d["last"]],[20]*4)
        h[1].reverse()
        with self.assertRaises(ValueError):
            quartet(h)
