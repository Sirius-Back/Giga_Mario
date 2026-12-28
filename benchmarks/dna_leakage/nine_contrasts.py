"""Matched reductions on held-out coding families. Technical seeds are nested."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from intervention import verified
from zsv import save


def scores(r):
    return dict(test_kin=int(r["test_kin"])/int(r["test_n"]),
                val_kin=int(r["val_kin"])/int(r["val_n"]),
                code_gap=float(r["gap"]),code_abs=abs(float(r["gap"])),
                code_error=1-float(r["zsv"]),gc_z=float(r["gc3_ridge_zsv"]),
                gc_gap=float(r["gc3_ridge_gap"]),gc_abs=abs(float(r["gc3_ridge_gap"])))


def reduce_pairs(rows,ref,alt):
    by=defaultdict(dict)
    for r in rows:
        k=r["panel"],r["seed"]
        if k in by[r["method"]]:
            raise ValueError("Duplicate run")
        if r["status"]=="ok":
            by[r["method"]][k]=scores(r)
        else:
            by[r["method"]][k]=None
    if not by[ref] or set(by[ref])!=set(by[alt]):
        raise ValueError("Pair grid mismatch")
    matched=defaultdict(list)
    for (p,s),a in by[ref].items():
        b=by[alt][p,s]
        if a and b:
            matched[p].append({k:a[k]-b[k] for k in a})
    total=sum(map(len,matched.values()))
    if not total:
        return
    for key in next(iter(matched.values()))[0]:
        x=[np.mean([r[key] for r in matched[p]]) for p in sorted(matched)]
        boot=np.random.default_rng(1393).choice(x,(20000,len(x))).mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        yield dict(reference=ref,candidate=alt,panels=len(x),matched=total,attempts=len(by[ref]),
                   metric=key,reduction=np.mean(x),low=lo,high=hi)


def run(source,out):
    info,rows=verified(source)
    result=[]
    for kind in sorted(set(r["kind"] for r in rows)):
        panel=[r for r in rows if r["kind"]==kind]
        for ref in ("hf_w7_t25","hf_w5_t20"):
            for alt in sorted(set(r["method"] for r in panel)-{ref}):
                for contrast in reduce_pairs(panel,ref,alt):
                    result.append(dict(kind=kind,**contrast))
    out.mkdir()
    save(out,result,source=info["scores_sha256"],bootstrap=1393,draws=20000)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
