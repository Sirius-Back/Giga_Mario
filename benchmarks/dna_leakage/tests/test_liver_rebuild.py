import unittest

import numpy as np
from liver_rebuild import assign_groups
from liver_panel import ARMS


class ExpandedLiver(unittest.TestCase):
    def cases(self):
        rows=[dict(species=s) for s in ("human","mouse") for _ in range(7)]
        rows+= [dict(species=s) for s in ("human","mouse") for _ in range(2)]
        groups=list("abcdefgABCDEFG")+["B","x","a","y"]
        groups[3]="c"
        groups[4]="A"
        groups[5]="f"
        data={}
        for sp,i,j,z in [("human",0,7,16),("mouse",7,0,14)]:
            data[sp+"_val"]=np.array([j])
            data[sp+"_test"]=np.array([j+1])
            data[sp+"_source_val"]=np.array([i+2 if i==7 else i+5])
            for role in (*ARMS,"pool"):
                data[sp+"_"+role]=np.arange(i+2,i+7)
            data[sp+"_zsv"]=np.array([z,z+1])
        return data,rows,groups

    def test_expanded_training_and_eval(self):
        data,rows,g=self.cases()
        new,merged,_=assign_groups(data,rows,g,set(range(18)),14)
        self.assertEqual(list(new["human_family"]),[2,6])
        self.assertEqual(list(new["human_hf_w7_t25"]),[2,4,6])
        self.assertEqual(list(new["human_zsv"]),[17])
        self.assertEqual(list(new["mouse_zsv"]),[15])
        self.assertEqual(merged[2]["block"],merged[3]["block"])
        self.assertEqual(len(data["human_family"]),5)

    def test_whole_failed_group_and_conflict(self):
        data,rows,g=self.cases()
        new,_,_=assign_groups(data,rows,g,set(range(18))-{3},14)
        self.assertEqual(list(new["human_family"]),[6])
        g[7]=g[8]
        with self.assertRaises(ValueError):
            assign_groups(data,rows,g,set(range(18)),14)
