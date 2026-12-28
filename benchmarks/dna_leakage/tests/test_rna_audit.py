import unittest

import numpy as np

from rna_audit import exposure


class Exposure(unittest.TestCase):
    def test_control_pool(self):
        f = np.repeat(np.arange(4),2)
        r = np.array(["train","val","train","test","train","train","zsv","zsv"])
        t,a,b = exposure(f,r)
        self.assertEqual(list(t),[0,2,4,5])
        self.assertEqual(list(a),[0])
        self.assertEqual(list(b),[4,5])
