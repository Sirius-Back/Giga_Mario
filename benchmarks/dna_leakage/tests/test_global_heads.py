import unittest

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"torch missing")
class Heads(unittest.TestCase):
    def test_isolation(self):
        from global_heads import GlobalCNN
        torch.manual_seed(1457)
        m = GlobalCNN(True)
        a = m(torch.ones(2,64,4))
        self.assertEqual(list(a.shape),[2,2,2,64])
        a[:,0].sum().backward()
        self.assertTrue(all(not p.grad.any() for p in m.aux.parameters()))
