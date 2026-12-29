"""Separate ranking, calibration and target support on the expanded reciprocal panels."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from external_calibration import affine, decomposition
from external_fit import dataset, transform, select
from intervention import verified
from tissue_rebuild import roles, directory, ORDERS, GROUPS, ARMS
from zsv import save

SIZES=(8,32,64,128)
TARGET=("val","test","zsv")


def reserve(items,data,src):
    used={items[i]["block"] for k in ("pool","source_val",*TARGET) for i in data[src+"_"+k]}
    representatives={}
    for i in data[src+"_support"]:
        if items[i]["species"]==src:
            raise ValueError("Wrong species for calibration")
        b=items[i]["block"]
        if b not in used:
            representatives.setdefault(b,i)
    if len(representatives)<max(SIZES):
        raise ValueError("Insufficient independent support")
    return np.array(list(representatives.values()),int)


def ranked(y,p):
    from scipy.stats import rankdata
    pos=y.sum(0)
    if np.any((pos==0)|(pos==len(y))):
        raise ValueError("Uninformative target")
    return float(np.mean(((rankdata(p,axis=0)*y).sum(0)-pos*(pos+1)/2)/(pos*(len(y)-pos))))


def restore(z,src,arm,x,y,selected):
    import torch
    from torch import nn
    path=directory(src,arm,"shared")
    with np.load(BytesIO(z.read(path+"/predictions.npz"))) as f:
        ids=f["ids"]
        q={k:ids[f[k]] for k in ("train","source_val",*TARGET)}
        expected=f["ctcf_selected"].astype(float)
    checkpoint=torch.load(BytesIO(z.read(path+"/states.pt")),map_location="cpu",weights_only=True)
    if int(selected["epoch"])!=checkpoint["epochs"]["ctcf"]:
        raise ValueError("Selection disagreement")
    net=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,8))
    net.load_state_dict(checkpoint["states"]["ctcf"])
    with torch.no_grad():
        xx=torch.tensor(transform(x,q["train"],True),dtype=torch.float32)
        p=(net(xx)*checkpoint["sd"]+checkpoint["mu"]).clamp(0,1).numpy()[:,select("ctcf")].astype(float)
    np.testing.assert_allclose(p[ids],expected,atol=5e-6,rtol=0.)
    # Keep every saved forecast exactly. Only the support records require new predictions.
    p[ids]=expected
    for k in TARGET:
        np.testing.assert_allclose(np.square(y[q[k]]-p[q[k]]).mean(),float(selected[k]),atol=1e-10,rtol=0)
    return p,q


def correction(x,y,kind):
    if kind=="raw":
        return np.zeros(x.shape[1]),np.ones(x.shape[1])
    if kind=="shift":
        return (y-x).mean(0),np.ones(x.shape[1])
    if kind=="affine":
        return affine(x,y)
    raise ValueError("Unknown calibration")


def evaluate(p,y,q,support,detail):
    if any(set(v)&set(support) for v in q.values()):
        raise ValueError("Support reuse")
    mu=y[q["train"]].mean(0)
    details={}
    for k in TARGET:
        obs,raw=y[q[k]],p[q[k]]
        err=np.square(obs-raw).mean()
        mc,disc,unc=np.mean([decomposition(a,b) for a,b in zip(obs.T,raw.T)],axis=0)
        np.testing.assert_allclose(err,mc-disc+unc,rtol=0,atol=1e-10)
        details[k]=dict(raw=err,miscalibration=mc,discrimination=disc,uncertainty=unc,
                        train_mean=np.square(mu-obs).mean(),auc=ranked(obs,raw),
                        shift_bias=np.square((obs-raw).mean(0)).mean())
    def evaluate_one(key,cal,kind,seed):
        a,b=correction(p[cal],y[cal],kind)
        out=dict(**detail,origin=key,n=len(cal),kind=kind,seed=seed)
        for k in TARGET:
            obs=y[q[k]]
            t=(a+b*p[q[k]]).clip(0,1)
            out[k]=float(np.square(t-obs).mean())
            out[k+"_auc"]=ranked(obs,t)
            out[k+"_constant"]=float(np.square(y[cal].mean(0)-obs).mean())
            for field,value in details[k].items():
                out[k+"_"+field if field!="auc" else k+"_raw_auc"]=float(value)
        out["gap"]=out["zsv"]-out["val"]
        return out
    yield evaluate_one("source",q["train"],"raw",-1)
    yield evaluate_one("source_selection",q["source_val"],"affine",-1)
    for seed in range(156700,156720):
        permutation=np.random.default_rng(seed).permutation(support)
        for n in SIZES:
            for kind in ("shift","affine"):
                yield evaluate_one("target",permutation[:n],kind,seed)


def run(root,mapping,primary,out):
    import torch
    torch.set_num_threads(1)
    meta,stats=verified(primary)
    if meta["graph"]!=GROUPS or meta["model"]!="tissue_mlp" or not meta["traditional"]:
        raise ValueError("Wrong training cohort")
    rows,groups,x,y=dataset(root,"tissue_mlp")
    y=y[:,select("ctcf")]
    data,items,_=roles(rows,groups,mapping)
    src="mouse"
    support=reserve(items,data,src)
    index={(int(r["order"]),r["method"]):r for r in stats if r["source"]==src and
           r["assay"]=="ctcf" and r["draw"]=="-1" and r["stage"]=="selected"}
    if len(index)!=100:
        raise ValueError("Incomplete checkpoint index")
    result=[]
    for order in ORDERS:
        with ZipFile(primary/f"fixed_{order}.zip") as z:
            for arm in ARMS:
                p,q=restore(z,src,arm,x,y,index[order,arm])
                if {items[i]["block"] for i in support}&{items[i]["block"] for v in q.values() for i in v}:
                    raise ValueError("Linked support")
                result.extend(evaluate(p,y,q,support,dict(order=order,method=arm)))
        print(order,len(result),flush=True)
    if len(result)!=12960:
        raise ValueError("Missing comparisons")
    out.mkdir()
    save(out,result,graph=GROUPS,primary=meta["scores_sha256"],support=len(support),
         support_sha256=hashlib.sha256(support.astype("<i8").tobytes()).hexdigest(),
         note="Source selection reuses checkpoint validation. Target support is few-shot calibration. PAV only diagnoses error.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","mapping","primary","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
