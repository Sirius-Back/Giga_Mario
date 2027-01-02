"""Separate changes in predictive dispersion from target association."""
import argparse
from pathlib import Path

import numpy as np

from intervention import verified
from zsv import save


def parts(y,p):
    y0,p0=y-y.mean(),p-p.mean()
    v=dict(spread=np.mean(p0**2),bias=(p.mean()-y.mean())**2,association=-2*np.mean(y0*p0))
    if abs(sum(v.values())+np.var(y)-np.mean((p-y)**2))>1e-10:
        raise ValueError("MSE decomposition")
    return v


def audit(source,out):
    meta,rows=verified(source)
    scores={(int(r["seed"]),r["task"],r["model"],r["arm"]):r for r in rows}
    result=[]
    for seed,task,m,arm in scores:
        if arm!="present" or not task.startswith("expression_"):
            continue
        with np.load(source/f"{seed}.npz") as f:
            y=f[task]
            n=len(y)//5
            values={}
            for a in ("present","absent"):
                p=f[f"{a}_{task}_{m}"]
                for role,q in (("val",slice(3*n,3*n+n//2)),("zsv",slice(4*n,5*n))):
                    values[a,role]=parts(y[q],p[q])
                    if abs(float(scores[seed,task,m,a][role])-np.mean((p[q]-y[q])**2))>1e-10:
                        raise ValueError("Score drift")
        delta={k:sum(sign*(values[a,"zsv"][k]-values[a,"val"][k]) for a,sign in
                     (("present",1),("absent",-1))) for k in values["present","val"]}
        d=float(scores[seed,task,m,"present"]["gap"])-float(scores[seed,task,m,"absent"]["gap"])
        if abs(sum(delta.values())-d)>1e-10:
            raise ValueError("Change in gap")
        result.append(dict(seed=seed,task=task,model=m,delta=d,**delta))
    out.mkdir(parents=True,exist_ok=False)
    save(out,result,source=meta["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        p.add_argument("--"+key,type=Path,required=True)
    audit(**vars(p.parse_args()))
