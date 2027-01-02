import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cad_transfer import GUARD, check_probes, equal_width, pool
from nt_transfer import fit, ROLES


def probes():
    data=[]
    for device,scan,n in (("cpu","recurrence",2),("cuda","extension",25)):
        m=dict(commit=GUARD,seed=1559,short=23,full_batch=n,weights="weights",device=device,
               scan=scan,random_file="archive",gpu="test",torch="testing",scores_sha256=device)
        rows=[dict(origin=k,start_encoder=k,parameters=7725312,grad_tensors=274,grad_relative=1e-5,
                   peak_bytes=9,repeat_relative=0.,updated="temporary") for k in ("pretrained","random")]
        data.append((m,rows))
    return data


class PHBudget(unittest.TestCase):
    def test_requires_matching_checks(self):
        def read(p):
            return check_probes(*p,"weights","extension","archive")
        self.assertEqual(read(probes())["features"],256)
        for k,bad in (("grad_relative","nan"),("grad_tensors",273),("start_encoder","wrong"),
                      ("peak_bytes",0),("updated","pretrained")):
            p=probes()
            p[1][1][0][k]=bad
            with self.assertRaises(ValueError):
                read(p)
        for k in ("commit","seed","short","full_batch","weights","scan","random_file"):
            p=probes()
            p[0][0][k]="wrong"
            with self.assertRaises(ValueError):
                read(p)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Requires PyTorch")
    def test_center_before_padding(self):
        import torch
        x=torch.randn(7,256,dtype=torch.float64)+10
        x[0]=1.
        adjusted=equal_width(x)
        norm=torch.nn.functional.layer_norm
        expected=norm(x,(256,))
        result=norm(adjusted,(512,))
        torch.testing.assert_close(result[:,:256],expected*2**.5)
        torch.testing.assert_close(result[:,256:],torch.zeros_like(x))
        with self.assertRaises(ValueError):
            equal_width(torch.zeros(5,512))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Requires PyTorch")
    def test_paired_frozen_and_tuned(self):
        import torch
        n=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,n)
        torch.set_num_threads(1)
        x=np.random.default_rng(42).integers(7,11,(30,2,300))
        q={k:np.arange(6*i,6*i+6) for i,k in enumerate(ROLES)}
        y=np.tile([[0,1]*4,[1,0]*4],(15,1)).astype(float)
        tag=dict(source="mouse",method="family",order=155400,draw=-1,origin="random")
        with TemporaryDirectory() as d:
            receipts=[]
            for tune in (False,True):
                torch.manual_seed(1559)
                net=torch.nn.Embedding(11,256)
                metrics,info=fit(net,x,y,q,"shared",tune,"cpu",tag,Path(d)/str(tune),
                                 epochs=2,batch=3,pool=pool)
                self.assertEqual(len(metrics),4)
                self.assertEqual(info["start_encoder"]!=info["final_encoder"],tune)
                receipts.append(info)
            for k in ("start_head","start_encoder","order_sha256"):
                self.assertEqual(receipts[0][k],receipts[1][k])
