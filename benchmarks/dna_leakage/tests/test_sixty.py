import unittest

import numpy as np
from external_sixty import pick,ARM


class Sixty(unittest.TestCase):
    def test_mask(self):
        g={"pool":np.arange(900),ARM:np.arange(200,850)}
        tr=pick(g,155400)
        self.assertEqual(len(set(tr)),550)
        self.assertGreaterEqual(min(tr),200)
        self.assertLess(max(tr),850)
        g[ARM]=tr[:549]
        with self.assertRaises(ValueError):
            pick(g,155400)
