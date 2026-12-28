import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class Matched(unittest.TestCase):
    def test_require_every_active_head(self):
        from matched import reached
        self.assertFalse(reached({0:.999,1:.99},[0,1]))
        self.assertTrue(reached({0:.995,1:.4},[0]))

    def test_exposure(self):
        from matched import preflight
        from train_probe import make_panel, partition
        for arm in (True,False):
            stats = preflight(partition(make_panel(301), arm))
            self.assertEqual(stats["val_kin"], 128*int(arm))
            self.assertEqual(stats["zsv_kin"], 0)
