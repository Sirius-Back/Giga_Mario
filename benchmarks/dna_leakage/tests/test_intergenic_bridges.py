import unittest

from intergenic_bridges import summarize,components,best_small


def point(k):
    return dict(forward=k,back=k,human="chr1",mouse="chr2",start_h=500*k,start_m=500*k)


class Bridges(unittest.TestCase):
    def setUp(self):
        # Excluded middle observations join two otherwise disjoint chains.
        self.points=[point(i) for i in range(5)]
        self.points[1]["forward"]=0
        self.points[2]["back"]=3
        self.rows={i:dict(local=1 if i==2 else i,coarse=0 if i<4 else 4,
                          keep=str(int(i not in (1,2)))) for i in range(5)}
        self.mapped={i:dict(local_pass="1",local_joint=i,coarse_pass=str(int(i==4)),
                            coarse_joint=4 if i==4 else "") for i in (0,3,4)}

    def test_removed_word_bridge_and_strict_denominator(self):
        s={r["stage"]:r for r in summarize(self.points,self.rows,self.mapped,300)}
        self.assertEqual([s[k]["groups"] for k in ("parent","spatial","full","after_history","after_projection")],
                         [3,3,2,3,3])
        self.assertEqual((s["full"]["measured"],s["full"]["smaller_upper"]),(3,1))
        self.assertEqual((s["strict"]["measured"],s["strict"]["smaller_upper"]),(1,0))

    def test_physical_overlap_in_either_genome(self):
        self.points[2]["start_m"]=799
        links,_=components(self.points,self.rows,self.mapped,300,"spatial")
        self.assertEqual(links[0],links[3])
        self.points[2]["start_m"]=800
        links,_=components(self.points,self.rows,self.mapped,300,"spatial")
        self.assertNotEqual(links[0],links[3])

    def test_rejects_split_historical_component(self):
        self.rows[1]["coarse"]=9
        with self.assertRaises(ValueError):
            components(self.points,self.rows,self.mapped,300,"full")

    def test_reverse_labels_must_not_collide_with_forward(self):
        self.points[4]["back"]=0
        self.points[0]["back"]=9
        links,_=components(self.points,self.rows,self.mapped,300,"parent")
        self.assertNotEqual(links[0],links[4])

    def test_exact_packing_below_half_when_no_equal_split(self):
        self.assertEqual(best_small([3,3,3,1]),4)
        self.assertEqual(best_small([2814,31,34]),65)
        self.assertEqual(best_small([5,2,2,1]),5)
        self.assertEqual(best_small([50]),0)
        with self.assertRaises(ValueError):
            best_small([0])
