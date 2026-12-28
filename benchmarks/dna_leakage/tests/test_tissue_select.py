import unittest

import numpy as np

from tissue_select import checkpoints


class Select(unittest.TestCase):
    def test_isolate_assays(self):
        y=np.zeros((6,8))
        y[0]=1
        q=dict(train=[0],val=[1],source_val=[2],zsv=[3],test=[4])
        h=np.zeros((3,6,8))
        h[0,2,:4]=1
        h[:2,1,4:]=1
        a=list(checkpoints(h,y,q,"shared"))
        self.assertEqual([r["epoch"] for r in a],[2,1,1,3])
        y[3:]=1
        b=list(checkpoints(h,y,q,"shared"))
        self.assertEqual([r["epoch"] for r in b],[2,1,1,3])
