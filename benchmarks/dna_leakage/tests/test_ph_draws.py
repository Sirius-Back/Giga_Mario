import unittest
import numpy as np
from external_composition import check_draw


class Draws(unittest.TestCase):
    def test_require_distinct_encoder_draws(self):
        ref=dict(model="PH",seed=1559,random=True)
        meta=dict(ref,seed=15800)
        prev={1559:np.zeros((2,3))}
        x=np.ones((2,3))
        check_draw(meta,ref,x,prev)
        for bad in (ref,dict(meta,random=False),dict(meta,model="NT")):
            with self.assertRaises(ValueError):
                check_draw(bad,ref,x,prev)
        for y in (x*0,x*np.nan):
            with self.assertRaises(ValueError):
                check_draw(meta,ref,y,prev)
