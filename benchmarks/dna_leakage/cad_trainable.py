"""Trainable bidirectional Caduceus-PH with separate numerical and resource checks."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from caduceus_cpu import WEIGHTS, ph_components, tokens
from frozen_tissue import COHORT, EXTERNAL, RC, load
from intervention import verified
from nt_transfer import INITIAL, BATCH, checksum
from profile_panel import sha
from zsv import save

EXTENSION="c8f845ec33a2dedc50531329551cbdc739b60cbc2780be5ae3fd155a72559e9a"
WHEEL="7201849146fb3b517e1a89741c4042596652dea24f44a94e4a83e6246353f49e"
RANDOM_FILE="fa991ef4dbdf2a2234d5b8d8e6b6c894451fabe8594bfd9864c7ddd3551c1ec9"
RANDOM_STATE="9ebba426c8fad3a5b5ea103c142c923381149138d2040ab6f42cb968974c9a94"


def cuda_scan():
    from importlib.metadata import version
    if torch.cuda.get_device_capability()<(7,5):
        raise RuntimeError("The pinned wheel needs a newer GPU than a GTX 1080")
    import selective_scan_cuda
    if version("mamba_ssm")!="2.3.2.post1" or sha(Path(selective_scan_cuda.__file__))!=EXTENSION:
        raise ValueError("Unverified scan extension")
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    return selective_scan_fn


def strand_tokens(sequences):
    if any(len(s)!=300 for s in sequences):
        raise ValueError("Expected 300-base windows")
    return np.array([[tokens(s),tokens(s.translate(RC)[::-1])] for s in sequences],dtype=np.int64)


def normalize(x,scale):
    return scale*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)


def mix(m,x,scan):
    if scan is None:
        return m.slow_forward(x)
    z,gate=m.in_proj(x).transpose(1,2).chunk(2,dim=1)
    u=F.silu(m.conv1d(z)[:,:,:x.shape[1]]).contiguous()
    t,b,c=m.x_proj(u.transpose(1,2)).split([16,16,16],dim=-1)
    delta=F.softplus(m.dt_proj(t)).transpose(1,2).contiguous()
    y=scan(u,delta,-torch.exp(m.A_log),b.transpose(1,2).contiguous(),
           c.transpose(1,2).contiguous(),m.D)
    return m.out_proj((y*F.silu(gate)).transpose(1,2))


class Block(nn.Module):
    def __init__(self,norm,forward_mixer,reverse_mixer):
        super().__init__()
        self.scale=nn.Parameter(norm)
        self.fwd,self.rev=forward_mixer,reverse_mixer
        for key in ("in_proj","out_proj"):
            a,b=getattr(self.fwd,key),getattr(self.rev,key)
            if not torch.equal(a.weight,b.weight):
                raise ValueError("Inconsistent projection weights")
            setattr(self.rev,key,a)

    def forward(self,x,scan):
        h=normalize(x,self.scale)
        return x+(mix(self.fwd,h,scan)+mix(self.rev,h.flip(1),scan).flip(1))


class Encoder(nn.Module):
    def __init__(self,components,scan):
        super().__init__()
        embedding,last,layers=components
        self.embedding=nn.Embedding.from_pretrained(embedding,freeze=False)
        self.layers=nn.ModuleList(Block(*layer) for layer in layers)
        self.scale=nn.Parameter(last)
        self.scan=scan

    def forward(self,ids):
        x=self.embedding(ids)
        for block in self.layers:
            if self.training and torch.is_grad_enabled():
                x=checkpoint(block,x,self.scan,use_reentrant=False,preserve_rng_state=False)
            else:
                x=block(x,self.scan)
        return normalize(x,self.scale)


def pooled(encoder,x):
    if x.ndim!=3 or tuple(x.shape[1:])!=(2,300):
        raise ValueError("Expect both orientations at full length")
    y=encoder(x.flatten(0,1)).mean(1)
    return y.reshape(len(x),2,-1).mean(1)


def restore(net,path,digest=RANDOM_FILE,state=RANDOM_STATE):
    if sha(path)!=digest:
        raise ValueError("Unexpected random PH archive")
    from safetensors.torch import load_file
    net.load_state_dict(load_file(path),strict=True)
    if checksum(net)!=state:
        raise ValueError("Random PH weights differ after loading")


def model(root,random,scan,initial=None):
    torch.manual_seed(INITIAL)
    m=Encoder(ph_components(root/"input/cad",random),scan)
    if len(m.layers)!=16 or m.embedding.weight.shape[1]!=256:
        raise ValueError("Wrong PH geometry")
    if random and initial is not None:
        restore(m,initial)
    return m


def gradients(net,ids,probe):
    net.zero_grad(set_to_none=True)
    values=net(ids)
    (values*probe).sum().backward()
    grads={}
    for name,p in net.named_parameters():
        if p.grad is None:
            raise ValueError("Missing gradient "+name)
        grads[name]=p.grad.detach().cpu().clone()
    return values.detach().cpu(),grads


def compare(first,second):
    a,g=first
    b,h=second
    torch.testing.assert_close(a,b,rtol=5e-4,atol=5e-4)
    if set(g)!=set(h) or not g:
        raise ValueError("Incomplete gradients")
    worst=0.
    numer=denom=0.
    for k in g:
        torch.testing.assert_close(g[k],h[k],rtol=5e-3,atol=5e-5,msg=lambda msg:k+" "+msg)
        delta=g[k]-h[k]
        worst=max(worst,float(delta.abs().max()))
        numer+=float(delta.square().sum())
        denom+=float(g[k].square().sum())
    if not denom>0 or not numer<=denom*(.002**2):
        raise ValueError("Gradient norm mismatch")
    return dict(forward_max=float((a-b).abs().max()),grad_max=worst,
                grad_relative=(numer/denom)**.5,grad_tensors=len(g))


def cached(root,random,indices):
    folder=root/("cad_random" if random else "cad_pre")
    m,rows=verified(folder)
    path=folder/"features.npz"
    if (m["cohort"]!=COHORT or m["external"]!=EXTERNAL or m["model"]["sha256"]!=WEIGHTS or
            m["random"]!=random or m["seed"]!=INITIAL or len(rows)!=1 or rows[0]["sha"]!=sha(path)):
        raise ValueError("Unpaired frozen controls")
    with np.load(path) as a:
        locations={i:j for j,i in enumerate(a["index"])}
        return a["x"][[locations[i] for i in indices]]


def recurrent(u,dt,a,b,c,d):
    """Small CPU oracle for testing the explicit projection and state layout."""
    state=u.new_zeros((*u.shape[:2],a.shape[1]))
    values=[]
    for j in range(u.shape[-1]):
        t=dt[:,:,j,None]
        state=torch.exp(t*a)*state+t*b[:,None,:,j]*u[:,:,j,None]
        values.append((state*c[:,None,:,j]).sum(2)+u[:,:,j]*d)
    return torch.stack(values,dim=-1)


def check_model(root,random,ids,device,scan,initial=None):
    net=model(root,random,None,initial).eval()
    digest=checksum(net)
    x=torch.from_numpy(ids)
    short=x[:1,:,:23].flatten(0,1)
    probe=torch.randn((2,23,256),generator=torch.Generator().manual_seed(1622))/(2*23*256)**.5
    cpu=gradients(net,short,probe)
    net.zero_grad(set_to_none=True)
    net.scan=scan
    net.to(device).train()
    if checksum(net)!=digest:
        raise ValueError("Parameter transfer failed")
    for block in net.layers:
        if block.fwd.in_proj is not block.rev.in_proj or block.fwd.out_proj is not block.rev.out_proj:
            raise ValueError("Untied directions")
    current=gradients(net,short.to(device),probe.to(device))
    result=compare(cpu,current)
    result["start_encoder"]=digest
    result["parameters"]=sum(p.numel() for p in net.parameters())
    if device=="cpu":
        return result
    repeat=gradients(net,short.to(device),probe.to(device))
    result["repeat_relative"]=compare(current,repeat)["grad_relative"]
    net.zero_grad(set_to_none=True)
    return result,net


def measure(net,x,reference):
    torch.cuda.reset_peak_memory_stats()
    net.eval()
    with torch.no_grad():
        y=pooled(net,x)
        torch.testing.assert_close(y.cpu(),torch.as_tensor(reference).float(),rtol=5e-4,atol=5e-4)
        torch.testing.assert_close(y,pooled(net,x.flip(1)),rtol=5e-4,atol=5e-4)
        error=float(np.abs(y.cpu().numpy()-reference).max())
        torch.cuda.synchronize()
        start=time.monotonic()
        for _ in range(3):
            pooled(net,x)
        torch.cuda.synchronize()
        seconds=(time.monotonic()-start)/3
    opt=torch.optim.AdamW(net.parameters(),lr=3e-5,weight_decay=.01,foreach=False)
    net.train()
    target=torch.linspace(-1.,1.,y.shape[1],device=x.device)
    times=[]
    for _ in range(4):
        start=time.monotonic()
        opt.zero_grad(set_to_none=True)
        loss=(pooled(net,x)-target).square().mean()
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.monotonic()-start)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training smoke test")
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in net.parameters()):
        raise ValueError("Invalid full-window gradient")
    return dict(feature_max=error,eval_batch_seconds=seconds,train_batch_seconds=np.median(times[1:]),
                peak_bytes=torch.cuda.max_memory_allocated(),updated=checksum(net))


def run(root,out,cpu=False,initial=None):
    if out.exists():
        raise FileExistsError(out)
    if not cpu and initial is None:
        raise ValueError("GPU checks require the archived random start")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not cpu and not torch.cuda.is_available():
        raise RuntimeError("The training check requires a scheduled GPU")
    device="cpu" if cpu else "cuda"
    scan=recurrent if cpu else cuda_scan()
    rows,g=load(root)
    idx=g["mouse"]["source_val"][:BATCH]
    x=strand_tokens([rows[i]["dna"] for i in idx])
    if len(idx)!=BATCH:
        raise ValueError("Missing complete batch")
    records=[]
    for random in (False,True):
        checked=check_model(root,random,x,device,scan,initial)
        if cpu:
            stats=checked
            with torch.no_grad():
                net=model(root,random,recurrent,initial).eval()
                y=pooled(net,torch.from_numpy(x[:2])).numpy()
                ref=cached(root,random,idx[:2])
                np.testing.assert_allclose(y,ref,rtol=5e-4,atol=5e-4)
                stats["feature_max"]=float(np.abs(y-ref).max())
                del net
        else:
            stats,net=checked
            stats.update(measure(net,torch.as_tensor(x,device=device),cached(root,random,idx)))
            if stats["updated"]==stats["start_encoder"]:
                raise ValueError("Backbone stayed frozen")
            del net,checked
            torch.cuda.empty_cache()
        records.append(dict(origin="random" if random else "pretrained",**stats))
        print(records[-1],flush=True)
    if records[0]["start_encoder"]==records[1]["start_encoder"]:
        raise ValueError("Missing initialization contrast")
    out.mkdir()
    save(out,records,device=device,gpu="" if cpu else torch.cuda.get_device_name(),torch=torch.__version__,
         random_file=RANDOM_FILE if initial is not None else None,
         weights=WEIGHTS,scan="recurrence" if cpu else EXTENSION,seed=INITIAL,
         short=23,full_batch=2 if cpu else BATCH,note="Numerical checks only. No assay labels.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--initial",type=Path)
    run(**vars(p.parse_args()))
