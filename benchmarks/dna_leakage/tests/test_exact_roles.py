import unittest

import numpy as np

from exact_roles import exact


class ExactRoles(unittest.TestCase):
    def test_witness(self):
        def expand(sizes):
            return [(1,k) for k,n in enumerate(sizes) for i in range(n)]
        g=expand([68,45,38,31,26,22,16,16,15,14,12,1])
        q=exact(g,17)
        self.assertEqual(len(set(zip(q,g))),len(set(g)))
        self.assertEqual(set(q),{"val","test","train"})
        self.assertLessEqual(abs(sum(q=="train")-len(g)*.8),.01*len(g))
        np.testing.assert_array_equal(q,exact(g,17))
        self.assertIsNone(exact(expand([41,40,40,34,28,25,24,19,18,17,17,1]),21))
