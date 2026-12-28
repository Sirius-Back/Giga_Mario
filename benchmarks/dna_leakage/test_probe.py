import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for neural probes")
class TestProbe(unittest.TestCase):
    def test_paired_queries_and_fit(self):
        import numpy as np
        import torch
        from train_probe import make_panel, partition, Probe, WIDTH
        torch.set_num_threads(2)
        panel = make_panel(201)
        a, b = [partition(panel, exposed) for exposed in (False, True)]
        for role in ("val", "test", "external"):
            for x, y in zip(a[role], b[role]):
                np.testing.assert_array_equal(x, y)
        for arch in ("mlp", "local_cnn"):
            model = Probe(arch)
            logits = model(a["train"][0][:8])
            self.assertEqual(list(logits.shape), [8, 2, 2, WIDTH])
            logits.mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
