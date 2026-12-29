import tempfile
import unittest
from pathlib import Path

import numpy as np
from quantitative_fit import ROLES, binned, build, fit, infer, inputs, membership, objective, prepare, select

try:
    import torch
except ImportError:
    torch=None


def fixture():
    rng=np.random.default_rng(7)
    n=40
    seq=["".join(rng.choice(list("ACGT"),300)) for i in range(n)]
    roles={k:np.arange(8*i,8*i+8) for i,k in enumerate(ROLES)}
    ends=rng.integers(1,10,(n,8))
    ends[::5]=0
    level=np.log1p(ends)
    p=np.eye(60)[rng.integers(60,size=(n,8))]*(ends[:,:,None]>0)
    return seq,(level,p,ends),roles


class Indices(unittest.TestCase):
    def test_feature_order_and_source_scaling(self):
        seq,(y,p,n),q=fixture()
        tr=q["train"]
        x,_,_=inputs(["ACGT"*75]*2,[0],"bpnet_lite")
        np.testing.assert_array_equal(x[0,:,:4],np.eye(4))
        x,a,b=inputs(seq,tr,"gc_cpg")
        x1,a1,b1=inputs(seq[:8]+["T"*300]*32,tr,"gc_cpg")
        np.testing.assert_array_equal(x[tr],x1[tr])
        expected=prepare(y,n,tr)
        y[8:]=100
        n[8:]=0
        np.testing.assert_array_equal(expected,prepare(y,n,tr))
        q["test"][0]=tr[0]
        with self.assertRaises(ValueError):
            membership(q,len(seq))


@unittest.skipIf(torch is None,"PyTorch unavailable")
class SharedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_profile_mass_and_channel_order(self):
        v=torch.zeros(1,16,300)
        v[0,3,10]=10
        x=torch.softmax(binned(v),dim=-1)
        self.assertEqual(int(x[0,1].argmax()),3)
        self.assertAlmostEqual(float(x[0,1].sum()),1.,places=6)
        np.testing.assert_allclose(x[0,0].numpy(),np.full(60,1/60),atol=1e-8)

    def test_inactive_heads_and_empty_shape_do_not_train(self):
        a=torch.zeros(2,8,requires_grad=True)
        b=torch.randn(2,8,60,requires_grad=True)
        y=torch.ones(2,4)
        p=torch.zeros(2,4,60)
        p[1,:,2]=1.
        objective((a,b),y,p,torch.ones(4),select("ctcf")).backward()
        self.assertEqual(float(a.grad[:,:4].abs().sum()),0.)
        self.assertEqual(float(b.grad[:,:4].abs().sum()+b.grad[0].abs().sum()),0.)
        self.assertGreater(float(b.grad[1,:,2].abs().sum()),0.)

    def test_held_out_labels_cannot_change_training_or_epoch(self):
        seq,targets,q=fixture()
        alt=tuple(x.copy() for x in targets)
        alt[0][16:]*=10.
        alt[1][16:]=alt[1][16:,:,::-1]
        with tempfile.TemporaryDirectory() as d:
            saves=[]
            for j,t in enumerate((targets,alt)):
                out=Path(d)/str(j)
                traces,chosen=fit(seq,t,q,"shared","gc_cpg",33,out,epochs=3,batch=4)
                self.assertEqual(len(traces),3*8*2)
                saves.append(torch.load(out/"states.pt",weights_only=True))
            self.assertEqual(saves[0]["chosen"],saves[1]["chosen"])
            for e,state in saves[0]["states"].items():
                for k,v in state.items():
                    self.assertTrue(torch.equal(v,saves[1]["states"][e][k]))

    def test_bpnet_replay_and_identical_order(self):
        try:
            import bpnetlite
        except ImportError:
            self.skipTest("BPNet-lite unavailable")
        seq,targets,q=fixture()
        with tempfile.TemporaryDirectory() as d:
            digests=set()
            for mode in ("shared","atac","ctcf"):
                out=Path(d)/mode
                traces,chosen=fit(seq,targets,q,mode,"bpnet_lite",73,out,epochs=2,batch=4)
                saved=torch.load(out/"states.pt",weights_only=True)
                digests.add(saved["train_order"])
                cols=select(mode)
                self.assertEqual(len(chosen),2*len(cols))
                self.assertEqual(len(traces),4*len(cols))
                model=build(saved["arch"])
                model.load_state_dict(saved["states"][2])
                x=inputs(seq,q["train"],"bpnet_lite")[0]
                a,b=infer(model,torch.from_numpy(x),cols,saved["center"].numpy(),saved["scale"].numpy())
                with np.load(out/"predictions.npz") as p:
                    key="ctcf" if mode=="ctcf" else "atac"
                    np.testing.assert_array_equal(p[key+"_stomach_level_last"],a[:,0])
                    np.testing.assert_array_equal(p[key+"_stomach_shape_last"],b[:,0])
            self.assertEqual(len(digests),1)
