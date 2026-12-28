"""Compare first feasible assignment with feature-balanced whole groups."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from expression import arrays, evaluate, fit, gram, SEEDS
from intervention import verified
from quota_check import feasible
from zsv import integrity, save


def features(seq,species):
    x = np.asarray([[(s.count("C")+s.count("G"))/len(s),s.count("CG")/len(s)] for s in seq])
    x = np.column_stack((species,x,x*x))
    return (x-x.mean(0))/np.maximum(x.std(0),1e-8)


def choose(group,x,seed,count=32):
    _,idx,w = np.unique(group,return_inverse=True,return_counts=True)
    n = len(group)
    if len(x)!=n or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    rng = np.random.default_rng(seed)
    movable = np.flatnonzero(w<=n*.11)
    options = []
    for _ in range(5000):
        order = rng.permutation(movable)
        if len(order)<2:
            break
        c = np.cumsum(w[order])
        # Allocate validation and test at opposite ends of the permutation.
        a = np.argmin(abs(c[:-1]-n*.1))+1
        b = np.argmin(abs(c[-1]-c[a-1:-1]-n*.1))+a
        sizes = np.array([c[b-1]-c[a-1]+n-c[-1],c[a-1],c[-1]-c[b-1]])
        if np.max(abs(100*sizes-n*np.array([80,10,10])))>n:
            continue
        role = np.zeros(len(w),int)
        role[order[:a]],role[order[b:]]=1,2
        q = role[idx]
        cost = sum(np.mean(x[q==i].mean(0)**2) for i in range(3))
        options.append((cost,np.array(["train","val","test"])[q]))
        if len(options)==count:
            return options[0],min(options,key=lambda p:p[0])
    raise ValueError("Insufficient proposals")


def run(source,run,out):
    meta,rows = verified(source)
    base,_ = verified(run)
    if base["source"]!=meta["scores_sha256"]:
        raise ValueError("Source mismatch")
    out.mkdir(parents=True,exist_ok=False)
    results = []
    for j in range(5):
        rec,dna,aa,sp,family,dev,code,y,z = arrays(rows,"promoter",j)
        grams = gram(dna,aa)
        x = features([dna[i] for i in dev],sp[dev])
        wd = run/f"promoter_{j}"
        with np.load(wd/"truth.npz") as f:
            np.testing.assert_array_equal(f["dev"],dev)
            np.testing.assert_array_equal(f["gene"],[r["gene"] for r in rec])
        for method in ("mgi","hf_w7_t25","hf_w5_t20"):
            with np.load(wd/f"{method}_0.npz") as f:
                group = f["group"]
            if not feasible(list(Counter(group).values())):
                continue
            saved = []
            for s in SEEDS:
                for arm,(cost,q) in zip(("first","balanced"),choose(group,x,[1459,j,s])):
                    if len(set(zip(group,q)))!=len(set(group)):
                        raise ValueError("Split group")
                    roles = np.full(len(rec),"zsv",dtype="U5")
                    roles[dev] = q
                    info = integrity(dict(enumerate(dna)),dict(enumerate(family)),dict(enumerate(roles)))
                    tr = np.flatnonzero(roles=="train")
                    pred = fit(grams,sp,tr,y,code)
                    results.append(dict(panel=j,method=method,arm=arm,seed=s,cost=cost,train_n=len(tr),
                                        **info,**evaluate(roles,pred,y,z,code)))
                    saved.append(dict(roles=roles,seed=s,arm=arm,**pred))
            np.savez_compressed(out/f"{method}_{j}.npz",**{k:np.stack([r[k] for r in saved]) for k in saved[0]})
    save(out,results,source=meta["scores_sha256"],baseline=base["scores_sha256"],proposals=32)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","run","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
