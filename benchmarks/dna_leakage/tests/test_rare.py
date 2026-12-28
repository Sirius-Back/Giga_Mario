import importlib.util
import unittest
import numpy as np


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","sklearn")), "Needs torch and sklearn")
class Rare(unittest.TestCase):
    def test_invisible_positive_collapse(self):
        from rare import describe
        y = np.array([0]*99+[1])
        a = describe(y, y*.3)
        self.assertEqual(a["no_recall"],1)
        self.assertEqual(a["positive_f1"],0)
        self.assertAlmostEqual(a["ap"],1)
        self.assertGreater(a["macro_f1"],.49)
