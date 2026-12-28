"""Separate abundance from centred tissue prediction by species and assay."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from expression import arrays,decomposition
from intervention import verified
from zsv import save


def partition(pred,target,sp,mask):
    total = np.zeros(3)
    for s in (0,1):
        q = mask & (sp==s)
        if not q.any():
            raise ValueError("Absent species")
        values = np.asarray(decomposition(pred[q]-target[q]))
        if not np.isfinite(values).all() or abs(values[0]-values[1:].sum())>1e-10:
            raise ValueError("Decomposition failed")
        total += values*q.sum()
        yield s,values
    np.testing.assert_allclose(total/mask.sum(),decomposition(pred[mask]-target[mask]),atol=1e-10)


def run(source,run,out):
    base,records = verified(source)
    meta,scores = verified(run)
    if base["scores_sha256"]!=meta["source"]:
        raise ValueError("Source mismatch")
    rows = []
    for j in range(5):
        _,_,_,sp,_,dev,_,y,z = arrays(records,"promoter",j)
        groups = defaultdict(list)
        for r in scores:
            if int(r["panel"])==j and r["status"]=="ok":
                groups[r["method"],r["start"]].append(r)
        for (m,start),batch in groups.items():
            with np.load(run/f"promoter_{j}"/f"{m}_{start}.npz") as f:
                data = {k:f[k] for k in ("seed","roles","ridge","mean")}
            np.testing.assert_array_equal(data["seed"],[int(r["seed"]) for r in batch])
            for i,r in enumerate(batch):
                for role in ("train","zsv"):
                    q = data["roles"][i]==role
                    if role=="zsv":
                        np.testing.assert_array_equal(np.flatnonzero(~q),dev)
                    for tag,target in (("primary",y),("replica",z)):
                        stats = [{},{}]
                        for model in ("ridge","mean"):
                            pred = data[model][i]
                            values = decomposition(pred[q]-target[q])
                            for k,v in zip(("rna","level","profile"),values):
                                if abs(float(r[f"{tag}_{model}_{k}_{role}"])-v)>1e-10:
                                    raise ValueError("Pooled score mismatch")
                            for s,v in partition(pred,target,sp,q):
                                stats[s].update({model+"_"+k:x for k,x in zip(("rna","level","profile"),v)})
                        for s,result in enumerate(stats):
                            rows.append(dict(panel=j,method=m,start=start,seed=r["seed"],species=("human","mouse")[s],
                                             assay=tag,role=role,n=int(sum(q & (sp==s))),**result))
    out.mkdir(parents=True,exist_ok=False)
    save(out,rows,baseline=meta["scores_sha256"],source=base["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","run","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
