"""Frozen encoder cohorts. No query labels or family IDs enter the encoder."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import types
import numpy as np
from intervention import verified
from tissue_data import RC,check
from tissue_groups import DIRECTIONS
from tissue_pool import COHORT
from zsv import save

EXTERNAL="fad9c033e80fb4818d67ba2535c9f2856dfb085f5134e0c4a11f118882462600"
NT={
    "config.json":"e20f497248c7cb264c7cd4582dbcfd52dc4cbf74a97fc711559b8c8f71c635db",
    "model.safetensors":"17e75af297556ea56828716d8aa539e8f12b8b625547204b74171ab91aa33569",
    "esm_config.py":"a44e859baa08465ecdcd76b0a73f6e4fe011245a212931c403de1149ae9613ec",
    "modeling_esm.py":"f2b003f45d2fa4f94e92d8bbef927b719dfdd7ab7c7a95743daa2b10ab140cb3",
    "vocab.txt":"c00e0ad166d6ab3f7540ebc92270392e581bb3106763412f29034b49323e1052",
}


def source_order(g,seed):
    pool=np.random.default_rng(seed).permutation(g["pool"])
    for arm in ("naive","family","hf_w7_t25"):
        keep=set(g[arm])
        tr=[int(i) for i in pool if i in keep][:550]
        if len(set(tr))!=550:
            raise ValueError("Incomplete eligibility")
        yield arm,np.array(tr)


def load(root):
    base=root.parent
    m,prev=verified(base/"20261228_v06/panels")
    e,ext=verified(root/"external")
    if m["scores_sha256"]!=COHORT or e["scores_sha256"]!=EXTERNAL:
        raise ValueError("Cohort mismatch")
    groups={}
    for sp in DIRECTIONS:
        p=base/"20261228_v07"/sp
        if verified(p)[0]["cohort"]!=COHORT:
            raise ValueError("Allocation mismatch")
        with np.load(p/"pools.npz") as f:
            groups[sp]=dict(f)
        groups[sp]["zsv"]=np.array([i for i,r in enumerate(ext,len(prev)) if r["species"]!=sp])
    return prev+ext,groups


def visible(groups):
    ids=set()
    for g in groups.values():
        for k in ("source_val","val","test","zsv"):
            ids.update(g[k])
        for _,tr in source_order(g,155400):
            ids.update(tr)
    return np.array(sorted(ids),dtype=int)


def nt_tokens(seq,vocab):
    if len(seq)!=300 or set(seq)-set("ACGT"):
        raise ValueError("Expected 300 resolved bases")
    return [vocab["<cls>"]]+[vocab[seq[j:j+6]] for j in range(0,len(seq),6)]


def nt_components(path,random):
    import torch
    from safetensors.torch import load_file
    for name,digest in NT.items():
        check(path/name,digest,"sha256")
    pkg=types.ModuleType("pinned_nt")
    pkg.__path__=[]
    sys.modules[pkg.__name__]=pkg
    for name in ("esm_config","modeling_esm"):
        spec=importlib.util.spec_from_file_location("pinned_nt."+name,path/(name+".py"))
        mod=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=mod
        spec.loader.exec_module(mod)
    cfg=sys.modules["pinned_nt.esm_config"].EsmConfig.from_json_file(str(path/"config.json"))
    model=mod.EsmForMaskedLM(cfg)
    if not random:
        model.load_state_dict(load_file(path/"model.safetensors"),strict=True)
    vocab={v:i for i,v in enumerate((path/"vocab.txt").read_text().splitlines())}
    model.eval()
    return model.esm,vocab


def nt_model(path,random):
    import torch
    encoder,vocab=nt_components(path,random)
    def f(seq):
        ids=torch.tensor([nt_tokens(s,vocab) for s in seq])
        h=encoder(ids,attention_mask=torch.ones_like(ids)).last_hidden_state
        return h[:,1:].mean(1)
    return f


def run(root,encoder,out,random,batch,threads,seed=1559):
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rows,groups=load(root)
    idx=visible(groups)
    path=root/"input"/encoder
    out.mkdir()
    t=time.monotonic()
    if encoder=="nt":
        fn=nt_model(path,random)
    else:
        from caduceus_cpu import cad_model
        fn=cad_model(path,random,out)
    result=[]
    with torch.inference_mode():
        for j in range(0,len(idx),batch):
            seq=[rows[i]["dna"] for i in idx[j:j+batch]]
            rc=[s.translate(RC)[::-1] for s in seq]
            b=(fn(seq)+fn(rc))/2
            if len(b)!=len(seq) or not torch.isfinite(b).all():
                raise ValueError("Embedding failure")
            result.append(b.numpy())
            if j%(batch*20)==0:
                print(j,len(idx),round(time.monotonic()-t,2),flush=True)
    x=np.concatenate(result)
    np.savez(out/"features.npz",index=idx,x=x)
    sha=hashlib.sha256((out/"features.npz").read_bytes()).hexdigest()
    save(out,[dict(rows=len(idx),width=x.shape[1],sha=sha)],external=EXTERNAL,cohort=COHORT,
         model=json.loads((path/"model.json").read_text()),random=random,seed=seed,
         seconds=time.monotonic()-t,torch=torch.__version__,threads=threads,batch=batch)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--encoder",choices=("nt","cad"),required=True)
    p.add_argument("--seed",type=int,default=1559)
    p.add_argument("--random",action="store_true")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=32)
    run(**vars(p.parse_args()))
