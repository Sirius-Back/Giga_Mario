import unittest

from rodent_primate_attrition import counts
from rodent_primate_projection import TARGETS


class Attrition(unittest.TestCase):
    def setUp(self):
        self.pairs=[dict(pair=i,joint=j) for i,j in enumerate([0,0,2,3])]
        self.tracks=[dict(pair=i,group=g,history_group=int(g==0),uncertain_group=int(g==0),
                          coordinate_pass=int(g==3),**{s:"complete" for s in TARGETS},
                          **{s+"_contact":0 for s in TARGETS}) for i,g in enumerate([0,0,0,3])]
        self.tracks[0].update(human_contact=1,mouse_contact=1)
        self.tracks[2]["mouse"]="partial"

    def test_overlap_counted_once(self):
        rows=list(counts(self.pairs,self.tracks))
        self.assertEqual(len(rows),12)
        a,b,c=[r for r in rows if r["assembly"]=="union"]
        self.assertEqual([a["contact_groups"],a["uncertain_groups"],a["clear_pairs"]],[1,1,2])
        self.assertEqual([b["contact_groups"],b["contact_pairs"]],[1,2])
        self.assertEqual([c["both_groups"],c["both_pairs"],c["clear_groups"]],[1,3,1])
        self.assertEqual([r["clear_pairs"] for r in rows if r["assembly"]=="mm39"],[4,4,4])

    def test_bad_paths(self):
        with self.assertRaises(ValueError):
            list(counts(self.pairs,self.tracks[:-1]))
        self.tracks[1]["coordinate_pass"]=1
        with self.assertRaises(ValueError):
            list(counts(self.pairs,self.tracks))
        self.tracks[1]["group"]=1
        with self.assertRaises(ValueError):
            list(counts(self.pairs,self.tracks))
