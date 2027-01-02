import unittest

import numpy as np

from new_domain import N,Q,world,design


class Transfer(unittest.TestCase):
    def test_isolation(self):
        x,fam,o,h,e=world(14830)
        b=N+2*Q
        np.testing.assert_array_equal(fam[b:b+2*Q],fam[:2*Q])
        np.testing.assert_array_equal(h[b:b+2*Q],h[:2*Q])
        self.assertFalse(set(fam[b+2*Q:b+3*Q])&set(fam[:b+2*Q]))
        self.assertEqual(len(set(o["coverage"])),256)
        self.assertEqual(sum(design(x[b+3*Q+o["coverage"][:16]])[:,1]!=0),8)
        self.assertTrue(np.all(x[b:b+2*Q,:4]==x[:2*Q,:4]))
