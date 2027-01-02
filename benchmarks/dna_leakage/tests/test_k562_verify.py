import unittest

import numpy as np

from k562_verify import compare


class Replay(unittest.TestCase):
    def test_bad_gap_and_broadcast(self):
        y=np.arange(4,dtype=float)
        role=np.array(["train","val","test","zsv"])
        result=dict(train=0,val=1,test=4,zsv=9,gap=8,test_gap=5,
                    train_null=0,val_null=1,test_null=4,zsv_null=9)
        self.assertEqual(compare(y,y*0,role,result)["gap"],8)
        with self.assertRaises(ValueError):
            compare(y,y[:,None],role,result)
        with self.assertRaises(ValueError):
            compare(y,y*0,role,dict(result,gap=-8))

    def test_external_track_uses_primary_train_mean(self):
        y=np.arange(4,dtype=float)
        role=np.array(["train","val","test","zsv"])
        result=dict(train=0,val=1,test=4,zsv=9,gap=8,test_gap=5,
                    train_null=1,val_null=0,test_null=1,zsv_null=4)
        self.assertEqual(compare(y,y*0,role,result,y+1)["gap"],8)
        with self.assertRaises(ValueError):
            compare(y,y*0,role,result)
