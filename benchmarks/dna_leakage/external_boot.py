"""Paired family resampling conditional on the frozen biological panels."""
import argparse
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from external_fit import dataset,design,fit,ROLES
from frozen_tissue import source_order,EXTERNAL,COHORT
from intervention import verified
from tissue_groups import DIRECTIONS
from tissue_data import ASSAYS
from tissue_fit import select
from zsv import save

ARMS=("family","hf_w7_t25")
SEED=1558
N=999


def labels(rows):
    # Old and external components are disjoint by construction.
    keys=[("external" if j>=8500 else "old",r["block"]) for j,r in enumerate(rows)]
    index={v:i for i,v in enumerate(sorted(set(keys)))}
    return np.array([index[v] for v in keys])


def multiplier(group,i):
    rng=np.random.default_rng([SEED,i])
    return rng.poisson(1,int(group.max())+1)[group]


def resample(q,w):
    out={k:np.repeat(idx,w[idx]) for k,idx in q.items()}
    if not all(map(len,out.values())):
        raise ValueError("Empty bootstrap population")
    return out


def draw(i):
    rows,groups,x,y,group,out=STATE
    weights=multiplier(group,i)
    order=155400+int(np.random.default_rng([i,SEED,1]).integers(20))
    records=[]
    for sp,g in groups.items():
        arms=dict(source_order(g,order))
        for arm in ARMS:
            q=resample(design(rows,g,sp,arms[arm]),weights)
            folder=out/f"{i:04d}_{sp}_{arm}"
            for rec in fit(x,y,q,"shared",15520,True,folder,boot=True):
                records.append(dict(draw=i,source=sp,method=arm,order=order,
                                    train_n=len(q["train"]),zsv_n=len(q["zsv"]),**rec))
    return records


def refit(root,out,workers):
    import torch
    global STATE
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,groups,x,y=dataset(root,"tissue_mlp")
    out.mkdir()
    STATE=(rows,groups,x,y,labels(rows),out)
    records=[]
    with get_context("fork").Pool(workers) as pool:
        for i,rec in enumerate(pool.imap(draw,range(N))):
            records.extend(rec)
            if i%20==0:
                print(i,len(records),flush=True)
    save(out,records,external=EXTERNAL,cohort=COHORT,replicates=N,seed=SEED,workers=workers)


def scores_by_family(root,sp,a,rows,y):
    output={}
    for m in ARMS:
        cube={k:[] for k in ("zsv","val","test")}
        for seed in range(155400,155420):
            with np.load(root/"tissue_mlp"/f"{sp}_{seed}_{m}_shared"/"predictions.npz") as f:
                p=f[a+"_selected"].astype(float)
                for k,v in cube.items():
                    ids=f["ids"][f[k]]
                    np.testing.assert_array_equal(output.setdefault(k,ids),ids)
                    v.append(((p[f[k]]-y[ids][:,select(a)])**2).mean(1))
        output[m]={k:np.column_stack(v) for k,v in cube.items()}
    return output


def weighted(measure,weights):
    total=weights.sum(1,keepdims=True)
    if np.any(total<=0):
        raise ValueError("Empty role")
    return (weights@measure)/total


def deltas(data,w):
    values=[]
    for arm in ARMS:
        z,v,t=[weighted(data[arm][k],w[k]) for k in ("zsv","val","test")]
        values.append(np.stack([z.mean(1),abs(z-v).mean(1),(z-v).mean(1),abs(z-t).mean(1)],axis=1))
    return values[1]-values[0]


def fixed(root,out):
    base,results=verified(root/"tissue_mlp")
    if base["external"]!=EXTERNAL:
        raise ValueError("External family mismatch")
    rows,groups,x,y=dataset(root,"tissue_mlp")
    group=labels(rows)
    n=10000
    output=[]
    for sp in DIRECTIONS:
        for a in ASSAYS:
            data=scores_by_family(root,sp,a,rows,y)
            for m in ARMS:
                t=[r for r in results if r["source"]==sp and r["method"]==m and r["stage"]=="selected"
                   and r["mode"]=="shared" and r["assay"]==a]
                for k in ("zsv","val","test"):
                    np.testing.assert_allclose(data[m][k].mean(0),[float(r[k]) for r in t],atol=1e-12,rtol=0)
            rng=np.random.default_rng([SEED,10000])
            # Generate every used family index in a common fixed order across directions.
            for j in range(0,n,250):
                weights=rng.poisson(1,size=(250,int(group.max())+1))
                w={k:weights[:,group[data[k]]] for k in ("zsv","val","test")}
                samples=deltas(data,w)
                for i,(z,ag,g,at) in enumerate(samples):
                    output.append(dict(source=sp,assay=a,draw=j+i,z=z,absolute=ag,gap=g,absolute_test=at))
    out.mkdir()
    save(out,output,external=EXTERNAL,cohort=COHORT,seed=SEED,replicates=n,input=base["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--refit",action="store_true")
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    if args.refit:
        refit(args.root,args.out,args.workers)
    else:
        fixed(args.root,args.out)
