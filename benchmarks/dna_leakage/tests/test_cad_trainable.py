import copy
import unittest

import importlib.util

if importlib.util.find_spec("torch"):
    import torch
    from torch import nn
    from cad_trainable import Block, Encoder, compare, gradients, pooled, recurrent, strand_tokens
else:
    torch=None


def tiny():
    m=nn.Module()
    m.in_proj=nn.Linear(4,16,bias=False)
    m.out_proj=nn.Linear(8,4,bias=False)
    m.conv1d=nn.Conv1d(8,8,4,padding=3,groups=8)
    m.dt_proj=nn.Linear(16,8)
    m.x_proj=nn.Linear(8,48,bias=False)
    m.A_log=nn.Parameter(torch.zeros(8,16))
    m.D=nn.Parameter(torch.ones(8))
    return m


@unittest.skipIf(torch is None,"PyTorch required for differentiable PH")
class TrainablePH(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("safetensors"),"safetensors required")
    def test_strict_random_archive(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from safetensors.torch import save_file
        from cad_trainable import checksum, restore, sha
        with TemporaryDirectory() as d:
            p=Path(d)/"random.safetensors"
            original=nn.Linear(4,3)
            net=nn.Linear(4,3)
            save_file(original.state_dict(),p)
            with self.assertRaises(ValueError):
                restore(net,p)
            with self.assertRaises(ValueError):
                restore(net,p,sha(p),"wrong")
            restore(net,p,sha(p),checksum(original))
            self.assertEqual(checksum(net),checksum(original))

    def test_strands(self):
        x=strand_tokens(["A"*300])
        self.assertEqual(x.shape,(1,2,300))
        self.assertTrue((x[:,0]==7).all() and (x[:,1]==10).all())
        with self.assertRaises(ValueError):
            strand_tokens(["C"*299])
        with self.assertRaises(ValueError):
            pooled(None,torch.zeros((1,1,300)))

    def test_state_and_skip(self):
        u=torch.tensor([[[1.,2.,3.]]])
        dt=torch.ones_like(u)
        a=torch.zeros(1,1)
        out=recurrent(u,dt,a,torch.ones_like(u),torch.ones_like(u),torch.tensor([2.]))
        torch.testing.assert_close(out,torch.tensor([[[3.,7.,12.]]]))

    def test_checkpoint_and_tied_parameters(self):
        torch.manual_seed(1622)
        m=tiny()
        with self.assertRaises(ValueError):
            Block(torch.ones(4),m,tiny())
        net=Encoder((torch.randn(16,4),torch.ones(4),[(torch.ones(4),m,copy.deepcopy(m))]),recurrent)
        layer=net.layers[0]
        self.assertIs(layer.rev.in_proj.weight,layer.fwd.in_proj.weight)
        self.assertIs(layer.rev.out_proj.weight,layer.fwd.out_proj.weight)
        self.assertIsNot(layer.rev.D,layer.fwd.D)
        x=torch.tensor([[7,8,9,10],[7,10,9,7]])
        y=torch.randn((2,4,4))
        a=gradients(net.eval(),x,y)
        b=gradients(net.train(),x,y)
        self.assertEqual(compare(a,b)["grad_relative"],0.)
        b[1].pop("scale")
        with self.assertRaises(ValueError):
            compare(a,b)
