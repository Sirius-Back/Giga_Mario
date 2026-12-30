import unittest

from pilot_stopping import analyze, pair


def trace(stop):
    return {i:dict(source_val=abs(i-stop),skill=.3,learned=1,zsv=i/100,gap=-i/200,
                   absolute_gap=i/200,test_gap=i/400,absolute_test_gap=i/400,
                   val=i*.015,test=i*.0075) for i in range(1,21)}


class PilotStopping(unittest.TestCase):
    def test_selected_gain_is_entirely_epoch_difference(self):
        rows=list(analyze(trace(6),trace(2)))
        self.assertEqual(len(rows),20)
        for r in rows:
            self.assertEqual((r["gain"],r["selected_gain"]),(0,1))
            self.assertAlmostEqual(r["selected_zsv"],.04)
            self.assertAlmostEqual(r["change_hf_absolute_gap"]-r["change_family_absolute_gap"],.02)

    def test_ties_and_external_values(self):
        h,f=trace(8),trace(2)
        h[1]["source_val"]=0
        h[1]["zsv"]=.99
        r=next(analyze(h,f))
        self.assertEqual((r["hf_stop"],r["family_stop"]),(1,2))
        self.assertEqual(r["selected_eligible"],1)
        f[2]["learned"]=0
        self.assertEqual(next(analyze(h,f))["selected_eligible"],0)
        self.assertEqual(next(analyze(h,f))["eligible"],1)

    def test_distance_and_missing_epoch(self):
        h,f=trace(3),trace(4)
        f[3]["skill"]=.39
        self.assertEqual(pair(h[3],f[3])["eligible"],0)
        del f[1]
        with self.assertRaises(ValueError):
            list(analyze(h,f))
