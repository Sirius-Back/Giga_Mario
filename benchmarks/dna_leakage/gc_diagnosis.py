"""Check GC3 train skill and distribution changes, including every failed external fit."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from intervention import verified
from zsv import save


def diagnose(y,x,tr,z,r):
    center=y[tr].mean()
    train=float(y[tr].var())
    null=float(((y[z]-center)**2).mean())
    if abs(null-float(r["null_mse"]))>1e-10:
        raise ValueError("Null mismatch")
    ols=float(r["gc3_ols_zsv"])
    ridge=float(r["gc3_ridge_zsv"])
    return dict(train_null=train,test_null=null,train_ols=float(r["gc3_ols_train"]),
                train_ridge=float(r["gc3_ridge_train"]),external_ols=ols,external_ridge=ridge,
                train_skill=int(float(r["gc3_ridge_train"])<train),ols_skill=int(ols<null),
                ridge_skill=int(ridge<null),x_train=float(x[tr].mean()),x_z=float(x[z].mean()),
                y_train=float(center),y_z=float(y[z].mean()),sd_train=float(y[tr].std()),
                sd_z=float(y[z].std()),r_train=float(np.corrcoef(x[tr],y[tr])[0,1]),
                r_z=float(np.corrcoef(x[z],y[z])[0,1]))


def run(source,out):
    base,records=verified(source)
    groups=defaultdict(list)
    for r in records:
        if r["status"]=="ok":
            groups[r["kind"],r["panel"],r["method"]].append(r)
    rows=[]
    for (kind,j,m),rr in groups.items():
        d=source/f"{kind}_{j}"
        with np.load(d/"truth.npz") as f:
            y,x=f["gc3"],f["visible"]
        with np.load(d/f"{m}.npz") as f:
            for role,seed,r in zip(f["roles"],f["seed"],rr,strict=True):
                if int(r["seed"])!=seed:
                    raise ValueError("Seed mismatch")
                stats=diagnose(y,x,role=="train",role=="zsv",r)
                rows.append(dict(kind=kind,panel=j,method=m,seed=int(seed),**stats))
    out.mkdir()
    save(out,rows,source=base["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
