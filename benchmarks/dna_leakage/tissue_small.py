"""Fixed-size sensitivity to the training capacity of reciprocal filters."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from tissue_groups import ARMS,DIRECTIONS
from tissue_fit import fit,inputs,sets
from zsv import save

N=125


def screen(rows,source,g,seed,n=N):
    pool=[i for i,r in enumerate(rows) if r["species"]==source and
          r["role"] in ("val","test","source","reserve")]
    queries=[i for i,r in enumerate(rows) if r["species"]!=source and r["role"] in ("val","test")]
    forbidden={g[i] for i in queries}
    eligible=[int(i) for i in np.random.default_rng(seed).permutation(pool) if g[i] not in forbidden]
    tr=eligible[:n]
    kin={rows[i]["block"] for i in tr}
    info=dict(capacity=len(eligible),status="ok" if len(tr)==n else "short")
    for role in ("val","test"):
        info[role+"_kin"]=sum(rows[i]["block"] in kin for i in queries if rows[i]["role"]==role)
    return info,tr


def groups(root,j,method,base):
    path=root/f"groups/{j}/{method}"
    meta,_=verified(path)
    if meta["cohort"]!=base["scores_sha256"]:
        raise ValueError("Wrong grouping input")
    with np.load(path/"training.npz") as f:
        return dict(zip(f["index"],f["groups"],strict=True))


def run(root,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    out.mkdir()
    results=[]
    attempted=[]
    for j in range(5):
        base,rows,x,y=inputs(root,j)
        for arm in ARMS:
            g=groups(root,j,arm,base)
            for k,sp in enumerate(DIRECTIONS):
                info,tr=screen(rows,sp,g,15380+j*2+k)
                seed=15210+2*j+k
                if info["status"]=="ok" and (y[tr].std(0)==0).any():
                    info["status"]="constant"
                item=dict(panel=j,source=sp,method=arm,seed=seed,**info)
                attempted.append(item)
                if info["status"]!="ok":
                    continue
                d=out/f"{j}_{sp}_{arm}"
                for rec in fit(x,y,sets(rows,sp,tr),"shared",seed,d):
                    results.append(dict(**item,ntrain=N,**rec))
                np.save(d/"indices.npy",tr)
        print(j,len(results),flush=True)
    save(out,results,cohort=base["scores_sha256"],attempts=attempted,
         n=N,torch=torch.__version__)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
