"""Audit how pooling the null affects apparent learning on random family labels."""
import argparse
from pathlib import Path

import numpy as np

from external_controls import SEEDS, TASKS, ROLES, draw, split, labels, losses
from intervention import verified
from zsv import save

SCORES="9dc75dc9df7d374f02b6d66238a2588500fa8e6b1676b8246b21a3baa4719e9d"
NULLS=("original","pooled","known")


def nulls(y,k,tr):
    if k is None:
        return (y[tr].mean(),y[tr].mean(),0.)
    return (y[tr].mean(0),y[tr].mean((0,1)),np.full(k,1/k))


def audit(data):
    cases={(int(r["seed"]),r["task"],r["model"],r["ordinary"]):r for r in data
           if r["signal"]=="family" and r["external"]=="clean"}
    if len(cases)!=len(SEEDS)*len(TASKS)*4:
        raise ValueError("Incomplete clean family controls")
    for seed in SEEDS:
        x,f=draw(seed)
        for task,_,k,variants in labels(x,f,seed):
            y=variants[1]
            for arm in ("absent","present"):
                parts=split(256,arm,"clean")
                tr=parts[0]
                if len(set(f[tr]))!=len(tr) or set(f[tr])&set(f[parts[-1]]):
                    raise ValueError("Invalid training or external families")
                for name,p in zip(NULLS,nulls(y,k,tr)):
                    loss=losses(y,p,k)
                    ref={role:float(loss[idx].mean()) for role,idx in zip(ROLES,parts)}
                    for model in ("shared_rule","rule_memory"):
                        r=cases[seed,task,model,arm]
                        if r["valid_zsv"]!="1" or int(r["zsv_kin"]) or int(r["zsv_exact_rc"]):
                            raise ValueError("Invalid external evaluation")
                        gains={role:ref[role]-float(r[role]) for role in ROLES}
                        passed=int(gains["val"]>0 and gains["test"]>0)
                        if name=="original":
                            if int(r["learned"])!=passed or any(
                                    abs(ref[s]-float(r["null_"+s]))>1e-12 for s in ROLES):
                                raise ValueError("Original baseline or decision changed")
                        yield dict(seed=seed,task=task,model=model,ordinary=arm,reference=name,
                                   passed=passed,**{"gain_"+s:g for s,g in gains.items()},
                                   **{"null_"+s:v for s,v in ref.items()})


def run(source,out):
    info,rows=verified(source)
    if info["scores_sha256"]!=SCORES or len(rows)!=2880:
        raise ValueError("Unexpected #1654 results")
    results=list(audit(rows))
    out.mkdir(parents=True,exist_ok=False)
    save(out,results,source=SCORES,
         note="Post hoc baseline sensitivity. No refits. Positive gain means lower loss than the reference.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
