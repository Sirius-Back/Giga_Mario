"""Repeat the fixed NT-v2 readout protocol with independent frozen encoder seeds."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from external_extend import expanded, verify_overlap
from external_fit import MODES, transform
from frozen_tissue import COHORT, EXTERNAL, NT, RC, load, nt_model
from intervention import verified
from reciprocal_heads import schedule
from tissue_rebuild import GROUPS, allocate, roles, run_grid
from zsv import save

SEEDS=(160300,160301,160302,160303)
BASELINE=1559
ACTIVE="56e72c1adfe1c2d1092f0b4c71c82c1e52acf3892e91c64dd847c82c1908907f"


def digest(x):
    return hashlib.sha256(x).hexdigest()


def active(pools):
    ids=sorted({int(j) for group in pools.values() for k in ("pool","source_val","val","test","zsv")
                for j in group[k]})
    idx=np.array(ids,dtype="<i8")
    if len(idx)!=6168 or digest(idx.tobytes())!=ACTIVE:
        raise ValueError("Wrong active roster")
    return idx


def encode(root,baseline,seed,folder,threads):
    import torch
    if seed not in SEEDS or threads<1 or folder.exists():
        raise ValueError("Use an unused directory and a registered seed")
    torch.set_num_threads(threads)
    rows,g,original,_=expanded(root,"nt_random",extra=baseline)
    idx=active(g)

    def batch(fn,ids):
        seq=[rows[i]["dna"] for i in ids]
        rc=[s.translate(RC)[::-1] for s in seq]
        return ((fn(seq)+fn(rc))/2).numpy()

    with torch.inference_mode():
        torch.manual_seed(BASELINE)
        controls=idx[::200]
        error=verify_overlap(original[controls],batch(nt_model(root/"input/nt",True),controls))
        torch.manual_seed(seed)
        fn=nt_model(root/"input/nt",True)
        values=[]
        for i in range(0,len(idx),32):
            values.append(batch(fn,idx[i:i+32]))
            if i%640==0:
                print(seed,i,len(idx),flush=True)
    rep=np.concatenate(values)
    if rep.shape!=(len(idx),512) or not np.isfinite(rep).all() or np.allclose(rep,original[idx]):
        raise ValueError("Unchanged or invalid encoder features")
    folder.mkdir()
    f=folder/"features.npz"
    np.savez(f,index=idx,x=rep)
    save(folder,[dict(sha=digest(f.read_bytes()),rows=len(idx),overlap=len(controls),error=error)],
         seed=seed,encoder=NT,cohort=COHORT,external=EXTERNAL,active_sha256=ACTIVE,threads=threads,
         torch=torch.__version__,pooling="Mean over 50 tokens excluding CLS, then strand mean.")


def read_features(root,baseline,seed,folder):
    if seed in ("pretrained",str(BASELINE)):
        key="nt_pre" if seed=="pretrained" else "nt_random"
        rows,g,x,y=expanded(root,key,extra=None if key=="nt_pre" else baseline)
        ref,_=verified(baseline/("heads_"+key))
        if digest(x[active(g)].astype("<f8").tobytes())!=ref["feature_sha256"]:
            raise ValueError("Original feature checksum mismatch")
        return rows,g,x,y
    if int(seed) not in SEEDS:
        raise ValueError("Unregistered seed")
    meta,stats=verified(folder)
    f=folder/"features.npz"
    if (meta["seed"]!=int(seed) or meta["encoder"]!=NT or meta["cohort"]!=COHORT
            or meta["external"]!=EXTERNAL or digest(f.read_bytes())!=stats[0]["sha"]):
        raise ValueError("Incorrect feature provenance")
    rows,g=load(root)
    idx=active(g)
    x=np.full((len(rows),512),np.nan)
    with np.load(f) as a:
        np.testing.assert_array_equal(a["index"],idx)
        if a["x"].shape!=(len(idx),512) or not np.isfinite(a["x"]).all():
            raise ValueError("Incomplete feature grid")
        x[idx]=a["x"]
    from tissue_data import ASSAYS,TISSUES
    y=np.array([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in rows],dtype=float)
    return rows,g,x,y


def spectrum(x):
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Expected finite matrix")
    z=x-x.mean(0)
    ev=np.linalg.eigvalsh(z.T@z/len(x)).clip(min=0.)
    if not ev.sum():
        return dict(total_variance=0.,rank=0.,leading=0.,nonconstant=0)
    p=ev[ev>0]/ev.sum()
    return dict(total_variance=float(ev.sum()),rank=float(np.exp(-p@np.log(p))),
                leading=float(p.max()),nonconstant=int((x.std(0)>1e-8).sum()))


def composition(x,y,train,selection):
    """Fixed ridge probe for GC and CpG on the source only."""
    if set(train)&set(selection) or not len(selection):
        raise ValueError("Overlap or empty selection")
    z=transform(x,train,False)
    tr=z[train]
    mu=y[train].mean(0)
    beta=np.linalg.solve(tr.T@tr+np.eye(tr.shape[1]),tr.T@(y[train]-mu))
    den=np.square(y[selection]-mu).mean(0)
    if not (den>0).all():
        raise ValueError("Constant composition")
    return 1-np.square(y[selection]-mu-z[selection]@beta).mean(0)/den


def diagnose(root,mapping,baseline,seed,folder,out):
    rows,g,x,_=read_features(root,baseline,seed,folder)
    data,items,_=roles(rows,g,mapping)
    blocks=np.array([r["block"] for r in items],dtype=object)
    seq=[r["dna"] for r in rows]
    y=np.array([[(s.count("G")+s.count("C"))/300,s.count("CG")/299] for s in seq])
    stats=[]
    for order in range(155400,155420):
        plans,_,_=allocate(data,rows,blocks,order,-1)
        for (src,arm),q in plans.items():
            if arm not in ("family","hf_w7_t25"):
                continue
            tr=q["train"]
            gc,cpg=composition(x,y,tr,q["source_val"])
            for name,matrix in (("raw",x[tr]),("standardized",transform(x[tr],np.arange(len(tr)),False))):
                stats.append(dict(source=src,arm=arm,order=order,scaling=name,gc=gc,cpg=cpg,
                                  **spectrum(matrix)))
    out.mkdir()
    save(out,stats,cohort=COHORT,external=EXTERNAL,graph=GROUPS,encoder_seed=seed,active_sha256=ACTIVE,
         feature_sha256=digest(x[active(g)].astype("<f8").tobytes()))


def matching(ref,rows):
    def index(records):
        keys=("draw","source","method","order","seed","mode","assay","stage")
        d={tuple(r[k] for k in keys):r["assignment"] for r in records}
        if len(d)!=len(records) or not d:
            raise ValueError("Empty or repeated score")
        return d
    if index(ref)!=index(rows):
        raise ValueError("Readout pairing mismatch")


def fit(root,mapping,baseline,seed,folder,out,workers):
    if int(seed) not in SEEDS:
        raise ValueError("Seeds cannot be tuned")
    rows,g,x,y=read_features(root,baseline,seed,folder)
    ref,base=verified(baseline/"heads_nt_random")
    if ref["graph"]!=GROUPS or len(base)!=14336 or ref["active_sha256"]!=ACTIVE:
        raise ValueError("Wrong comparison")
    run_grid(root,mapping,out,workers,x,y,rows,g,schedule(),"nt_random",MODES,False,
             n_features=512,active=6168,head_parameters=66696,encoder_seed=int(seed),
             feature_sha256=digest(x[active(g)].astype("<f8").tobytes()),active_sha256=ACTIVE,
             context=300,epochs=50,readout=ref["readout"],baseline=ref["scores_sha256"])
    meta,scores=verified(out)
    if meta["eligibility"]!=ref["eligibility"]:
        raise ValueError("Changed source eligibility")
    matching(base,scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("encode","diagnose","fit"))
    for name in ("root","mapping","baseline","folder","out"):
        p.add_argument("--"+name,type=Path,required=name!="out")
    p.add_argument("--seed",choices=["pretrained",str(BASELINE)]+list(map(str,SEEDS)),required=True)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.step=="encode":
        encode(a.root,a.baseline,int(a.seed),a.folder,a.workers)
    elif a.out is None:
        p.error("--out is required for diagnostics and fits")
    elif a.step=="diagnose":
        diagnose(a.root,a.mapping,a.baseline,a.seed,a.folder,a.out)
    else:
        fit(a.root,a.mapping,a.baseline,a.seed,a.folder,a.out,a.workers)
