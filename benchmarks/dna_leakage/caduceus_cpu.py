"""Caduceus-PH 16-layer CPU inference with a reference-checked Mamba scan."""
import ctypes
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
from tissue_data import check

WEIGHTS="1ab95562b7ee254d4fcbb559585550c3fed11177b82f813816ca5404493cd2f0"


def check_shapes(dt,a,b,c,u,output):
    if (dt.ndim!=3 or tuple(a.shape)!=(dt.shape[1],16) or tuple(b.shape)!=(dt.shape[0],dt.shape[2],16)
        or c.shape!=b.shape or dt.shape!=u.shape or dt.shape!=output.shape or
        max(dt.shape)>16384 or dt.shape[0]*dt.shape[2]*16>=2**31):
        raise ValueError("Invalid scan shape")
    for x in (dt,a,b,c,u,output):
        if not x.is_contiguous() or str(x.dtype)!="torch.float32" or x.device.type!="cpu":
            raise ValueError("Expected contiguous CPU float32")


SOURCE=Path(__file__).with_name("scan16.cpp")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out,arch):
    lib=out/"scan16.so"
    args=["g++","-std=c++17","-fopenmp","-ffast-math","-march="+arch,"-O3","-shared","-fPIC"]
    subprocess.run([*args,str(SOURCE),"-o",str(lib)],check=True)
    metadata=dict(source=digest(SOURCE),library=digest(lib),flags=args,
                  compiler=subprocess.check_output(["g++","-dumpfullversion"],text=True).strip())
    (out/"scan16.json").write_text(json.dumps(metadata,sort_keys=True)+"\n")


def install(source,out,expected):
    meta=source/"scan16.json"
    if digest(meta)!=expected:
        raise ValueError("Unexpected scan manifest")
    info=json.loads(meta.read_text())
    if info["source"]!=digest(SOURCE):
        raise ValueError("Unexpected scan source")
    shutil.copyfile(source/"scan16.so",out/"scan16.so")
    if info["library"]!=digest(out/"scan16.so"):
        raise ValueError("Unexpected scan library")
    shutil.copyfile(meta,out/"scan16.json")


def compiled(out):
    lib=out/"scan16.so"
    if "DNA_SCAN16_DIR" in os.environ:
        install(Path(os.environ["DNA_SCAN16_DIR"]),out,os.environ["DNA_SCAN16_SHA256"])
    else:
        build(out,"native")
    func=ctypes.CDLL(str(lib.resolve())).scan16
    func.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6
    func.restype=None
    return func


def apply(m,x,scan):
    import torch
    from torch.nn import functional as F
    z,gate=m.in_proj(x).transpose(1,2).chunk(2,dim=1)
    u=F.silu(m.conv1d(z)[:,:,:x.shape[1]]).contiguous()
    t,b,c=m.x_proj(u.transpose(1,2)).split([16,16,16],dim=-1)
    dt=F.softplus(m.dt_proj(t)).transpose(1,2).contiguous()
    a=-torch.exp(m.A_log)
    y=torch.empty_like(u)
    args=(dt,a,b.contiguous(),c.contiguous(),u,y)
    check_shapes(*args)
    scan(u.shape[0],u.shape[2],u.shape[1],*(v.data_ptr() for v in args))
    y=(y+m.D[None,:,None]*u)*F.silu(gate)
    return m.out_proj(y.transpose(1,2))


def tokens(s):
    return ["ACGT".index(v)+7 for v in s]


def ph_components(path,random):
    import torch
    from transformers.models.mamba.modeling_mamba import MambaMixer,MambaConfig
    from safetensors.torch import load_file
    check(path/"model.safetensors",WEIGHTS,"sha256")
    check(path/"config.json","8e2b4f516c0f991e232d1fbe2dcdd48b5174fc9355c63ff61d02338c68ef1d25","sha256")
    raw=load_file(path/"model.safetensors")
    data={k.removeprefix("caduceus.backbone."):v for k,v in raw.items()}
    emb=data.pop("embeddings.word_embeddings.weight")
    last=data.pop("norm_f.weight")
    if random:
        emb=torch.randn_like(emb)*.02
        last=torch.ones_like(last)
    cfg=MambaConfig(hidden_size=256,expand=2,time_step_rank=16,state_size=16,
                    conv_kernel=4,use_conv_bias=True,use_bias=False,hidden_act="silu")
    layers=[]
    for i in range(16):
        norm=data.pop(f"layers.{i}.norm.weight")
        pair=[]
        for direction in ("fwd","rev"):
            pre=f"layers.{i}.mixer.mamba_{direction}."
            m=MambaMixer(cfg,i).eval()
            weights={k[len(pre):]:data.pop(k) for k in list(data) if k.startswith(pre)}
            if direction=="rev":
                for k in ("in_proj.weight","out_proj.weight"):
                    weights[k]=pair[0].state_dict()[k]
            if not random:
                m.load_state_dict(weights,strict=True)
            else:
                with torch.no_grad():
                    delta=torch.exp(torch.empty(512).uniform_(-6.907755,-2.302585))
                    m.dt_proj.bias.copy_(torch.log(torch.expm1(delta)))
                    m.out_proj.weight.div_(4)
                    if pair:
                        m.in_proj=pair[0].in_proj
                        m.out_proj=pair[0].out_proj
            pair.append(m)
        layers.append((torch.ones_like(norm) if random else norm,*pair))
    if data:
        raise ValueError(list(data))
    return emb,last,layers


def cad_model(path,random,out):
    import torch
    emb,last,layers=ph_components(path,random)
    scan=compiled(out)
    def forward(ids,reference):
        x=emb[ids]
        def norm(t,w):
            return w*t*torch.rsqrt(t.square().mean(-1,keepdim=True)+1e-5)
        def run(m,t):
            return m(t) if reference else apply(m,t,scan)
        for w,f,r in layers:
            y=norm(x,w)
            x=x+(run(f,y)+run(r,y.flip(1)).flip(1))
        return norm(x,last)
    with torch.inference_mode():
        ids=torch.randint(7,11,(2,43))
        ref=forward(ids,True)
        fast=forward(ids,False)
        torch.testing.assert_close(fast,ref,rtol=3e-4,atol=3e-4)
        print("Full PH stack reference max error",float((fast-ref).abs().max()),flush=True)
    return lambda seq: forward(torch.tensor([tokens(s) for s in seq]),False).mean(1)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Build a portable PH scan on a compiler host")
    parser.add_argument("--out",required=True,type=Path)
    folder=parser.parse_args().out
    folder.mkdir()
    build(folder,"x86-64")
    print(digest(folder/"scan16.json"))
