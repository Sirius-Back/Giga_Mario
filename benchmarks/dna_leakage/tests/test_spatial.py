import unittest

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"torch missing")
class SpatialTests(unittest.TestCase):
    def test_sizes_and_gradients(self):
        from spatial import UNet1D,DilatedCNN
        torch.set_num_threads(2)
        for make in (UNet1D,DilatedCNN):
            m=make()
            y=m(torch.randn(4,64,4))
            self.assertEqual(list(y.shape),[4,2,2,64])
            y.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
