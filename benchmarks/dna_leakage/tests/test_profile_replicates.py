import unittest

import numpy as np

from profile_panel import aggregate,roster
from profile_replicates import agreement,compare


def profile(n,channel=0):
    data=np.zeros((len(n),300,2),np.int32)
    data[:,0,channel]=n
    return aggregate([data],[1000000])


class ReplicateQC(unittest.TestCase):
    def test_denominators_and_shape_support(self):
        a=profile([1,0,9,10,20,0])
        b=profile([0,2,20,12,25,0],1)
        s=agreement(a,b)
        self.assertEqual((s["both"],s["either"],s["n"]),(3,5,6))
        self.assertAlmostEqual(s["jaccard"],.6)
        self.assertAlmostEqual(s["shape_js"],np.log(2))
        for key in ("1_9","10_19","20_plus"):
            self.assertEqual(s[key+"_n"],1)
        self.assertEqual(agreement(a,a)["level_mse"],0)
        self.assertEqual(agreement(a,a)["shape_js"],0)

    def test_no_shared_signal_is_not_perfect_shape(self):
        s=agreement(profile([1,0]),profile([0,1]))
        self.assertTrue(np.isnan(s["shape_js"]))
        self.assertEqual(s["both"],0)
        self.assertEqual(s["jaccard"],0)

    def test_complete_locked_pair_inventory_and_singletons(self):
        from collections import defaultdict
        groups=defaultdict(list)
        for r in roster():
            groups[r["peak"]].append(r)
        output=[]
        for reps in groups.values():
            values={r["file"]:profile([0,1,2]) for r in reps}
            output.extend(compare(reps,values))
            with self.assertRaises(ValueError):
                list(compare([reps[0],reps[0]],values))
        self.assertEqual(sum(r["status"]=="pair" for r in output),13)
        self.assertEqual(sum(r["status"]=="single" for r in output),5)
        self.assertTrue(all(r["shape_js"]=="" for r in output if r["status"]=="single"))
        self.assertTrue(all(set(r)==set(output[0]) for r in output))
