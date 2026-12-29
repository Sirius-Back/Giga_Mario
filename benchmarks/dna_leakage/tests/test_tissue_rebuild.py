import unittest

import numpy as np
from tissue_rebuild import validate, allocate, ARMS
from liver_refit import resample


class TissueGraph(unittest.TestCase):
    def test_role_guards(self):
        blocks=np.array(list("abcdefab"))
        q=dict(train=np.array([0,1]),source_val=np.array([2]),val=np.array([3]),
               test=np.array([6]),zsv=np.array([5]))
        self.assertEqual(validate(blocks,q,"hf_w7_t25",2)["test_kin"],1)
        for arm in ("family","family_gc"):
            with self.assertRaises(ValueError):
                validate(blocks,q,arm,2)
        for role in ("source_val","zsv"):
            bad=dict(q)
            bad[role]=np.array([7])
            for arm in ARMS:
                with self.assertRaises(ValueError):
                    validate(blocks,bad,arm,2)
        with self.assertRaises(ValueError):
            allocate(None,None,None,155420,0)

    def test_shared_strata_and_repeated_units(self):
        blocks=np.array(list("abcdabcd"))
        plans={("h","a"):dict(train=np.arange(4)),("m","b"):dict(test=np.arange(4,8))}
        q,n,s=resample(blocks,plans,1600001)
        self.assertEqual((n,s),(1,0))
        self.assertEqual(len(q["h","a"]["train"]),4)
        np.testing.assert_array_equal(q["h","a"]["train"],q["m","b"]["test"]-4)
