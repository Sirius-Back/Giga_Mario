import unittest

import numpy as np
from reciprocal_heads import WIDTHS,matched,schedule


class HeadGrid(unittest.TestCase):
    def test_padding_and_bad_width(self):
        for model,width in WIDTHS.items():
            x=np.arange(3*width).reshape(3,width)
            y=matched(x,model)
            self.assertEqual(y.shape,(3,512))
            np.testing.assert_array_equal(y[:,:width],x)
            self.assertFalse(y[:,width:].any())
            with self.assertRaises(ValueError):
                matched(x[:,:-1],model)

    def test_orders_and_initializations(self):
        plan=schedule()
        self.assertEqual(plan[:20],[(-1,i,15520) for i in range(155400,155420)])
        rest=plan[20:]
        self.assertEqual([j for j,_,_ in rest],list(range(199)))
        self.assertEqual({o for _,o,_ in rest},set(range(155400,155420)))
        self.assertEqual(len({s for _,_,s in rest}),199)
        self.assertEqual(plan,schedule())
