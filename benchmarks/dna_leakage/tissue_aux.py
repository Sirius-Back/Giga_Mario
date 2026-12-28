"""Negative control for the information content of the auxiliary assay."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from tissue_data import ASSAYS
from tissue_groups import DIRECTIONS
from tissue_fit import fit,inputs,sets,select
from zsv import save


def shuffle(y,tr,primary,seed):
    aux=select(ASSAYS[1-ASSAYS.index(primary)])
    out=y.copy()
    order=np.random.default_rng(seed).permutation(tr)
    out[np.ix_(tr,aux)]=y[np.ix_(order,aux)]
    return out


def run(root,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    out.mkdir()
    results=[]
    for j in range(5):
        meta,rows,x,y=inputs(root,j)
        for arm in ("naive","family"):
            path=root/f"groups/{j}/{arm}"
            if verified(path)[0]["cohort"]!=meta["scores_sha256"]:
                raise ValueError("Membership")
            for k,sp in enumerate(DIRECTIONS):
                with np.load(path/"training.npz") as f:
                    q=sets(rows,sp,f[sp])
                seed=15210+2*j+k
                for a in ASSAYS:
                    ym=shuffle(y,q["train"],a,seed+1544)
                    d=out/f"{j}_{sp}_{arm}_{a}"
                    for rec in fit(x,ym,q,"shared",seed,d):
                        if rec["assay"]!=a:
                            continue
                        p=np.load(d/(rec["stage"]+".npy"))[:,select(a)]
                        err=(y[:,select(a)]-p)**2
                        for name,ids in q.items():
                            np.testing.assert_allclose(err[ids].mean(),rec[name],atol=1e-12,rtol=0)
                        results.append(dict(panel=j,source=sp,method=arm,seed=seed,**rec))
        print(j,len(results),flush=True)
    save(out,results,cohort=meta["scores_sha256"],offset=1544,torch=torch.__version__)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
