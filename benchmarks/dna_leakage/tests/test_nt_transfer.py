from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from nt_transfer import fit, epoch_order, pooled, source_targets, strand_tokens, ROLES

try:
    import torch
except ImportError:
    torch=None


class PairedInputs(unittest.TestCase):
    def test_strands_and_separate_rng(self):
        v={"<cls>":0,"AAAAAA":1,"TTTTTT":2}
        x=strand_tokens(["A"*300],v)
        self.assertEqual(x.shape,(1,2,51))
        self.assertTrue((x[:,0,1:]==1).all() and (x[:,1,1:]==2).all())
        a=epoch_order(55,3)
        np.testing.assert_array_equal(a,epoch_order(55,3))
        self.assertFalse(np.array_equal(a[0],a[1]))

    def test_target_scaling_uses_source(self):
        y=np.tile([[0,1],[1,0]],(8,1))
        idx=np.arange(4)
        mu,sd,z=source_targets(y,idx,[1])
        y[4:]=1
        np.testing.assert_array_equal(z,source_targets(y,idx,[1])[2])
        with self.assertRaises(ValueError):
            source_targets(y,np.arange(4,8),[0])


@unittest.skipIf(torch is None,"PyTorch unavailable")
class SharedTraining(unittest.TestCase):
    def setUp(self):
        n=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,n)
        torch.set_num_threads(1)

    @staticmethod
    def model():
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w=torch.nn.Embedding(10,512)
            def forward(self,ids,attention_mask):
                return SimpleNamespace(last_hidden_state=self.w(ids))
        torch.manual_seed(7)
        return Toy()

    def test_pool_excludes_class_token(self):
        net=self.model()
        x=torch.zeros((2,2,51),dtype=torch.long)
        x[:,0,1:]=1
        expected=(net.w.weight[0]+net.w.weight[1])/2
        torch.testing.assert_close(pooled(net,x)[0],expected)
        x[:,:,0]=2
        torch.testing.assert_close(pooled(net,x)[0],expected)

    def test_freezing_and_end_to_end_selection(self):
        q={k:np.arange(6*i,6*i+6) for i,k in enumerate(ROLES)}
        y=np.tile([[0,1]*4,[1,0]*4],(15,1)).astype(float)
        x=np.random.default_rng(42).integers(10,size=(30,2,51))
        tag=dict(source="mouse",method="family",order=155400,draw=-1,origin="random")
        with tempfile.TemporaryDirectory() as d:
            saves=[]
            for j,tune in enumerate([False,True,True]):
                out=Path(d)/str(j)
                alt=y.copy()
                if j==2:
                    alt[12:]=1.-alt[12:]
                stats,info=fit(self.model(),x,alt,q,"shared",tune,"cpu",dict(tag,tune=int(tune)),out,
                               epochs=2,batch=3)
                self.assertEqual(len(stats),4)
                self.assertEqual(info["start_encoder"]!=info["final_encoder"],tune)
                saved=torch.load(out/"states.pt",map_location="cpu",weights_only=True)
                saves.append((info,saved["epochs"]))
            self.assertEqual(len({s["start_head"] for s,_ in saves}),1)
            self.assertEqual(len({s["order_sha256"] for s,_ in saves}),1)
            self.assertEqual(saves[1],saves[2])

    def test_refits_change_head_and_order_preserving_initial_backbone(self):
        q={k:np.arange(6*i,6*i+6) for i,k in enumerate(ROLES)}
        q["train"][0]=1
        y=np.tile([[0,1]*4,[1,0]*4],(15,1)).astype(float)
        x=np.random.default_rng(42).integers(10,size=(30,2,51))
        with tempfile.TemporaryDirectory() as d:
            results=[]
            for j in (0,1):
                tag=dict(source="human",method="family",order=155400,draw=j,origin="pretrained",
                         seed=156800+j,tune=1)
                out=Path(d)/str(j)
                _,info=fit(self.model(),x,y,q,"ctcf",True,"cpu",tag,out,epochs=2,batch=3)
                params=torch.load(out/"states.pt",map_location="cpu",weights_only=True)
                self.assertEqual(params["head_seed"],tag["seed"])
                results.append(info)
            self.assertEqual(results[0]["start_encoder"],results[1]["start_encoder"])
            for name in ("order_sha256","start_head"):
                self.assertNotEqual(results[0][name],results[1][name])

    def test_change_only_readout_with_fixed_order(self):
        q={k:np.arange(6*i,6*i+6) for i,k in enumerate(ROLES)}
        y=np.tile([[0,1]*4,[1,0]*4],(15,1)).astype(float)
        x=np.random.default_rng(42).integers(10,size=(30,2,51))
        with tempfile.TemporaryDirectory() as d:
            results=[]
            for j in (0,1):
                tag=dict(source="human",method="family",order=155400,draw=-1,origin="random",
                         seed=171201+j,tune=0)
                out=Path(d)/str(j)
                _,info=fit(self.model(),x,y,q,"ctcf",False,"cpu",tag,out,epochs=2,batch=3,
                           order_seed=15520,encoder_seed=171210)
                params=torch.load(out/"states.pt",map_location="cpu",weights_only=True)
                self.assertEqual(params["encoder_seed"],171210)
                results.append(info)
            self.assertEqual(results[0]["order_sha256"],results[1]["order_sha256"])
            self.assertEqual(results[0]["start_encoder"],results[1]["start_encoder"])
            self.assertNotEqual(results[0]["start_head"],results[1]["start_head"])
