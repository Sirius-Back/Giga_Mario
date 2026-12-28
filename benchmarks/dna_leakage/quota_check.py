"""Exact feasibility of development quotas with indivisible groups."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from intervention import verified
from zsv import save


def feasible(sizes):
    if not sizes or min(sizes)<1:
        raise ValueError("Invalid group sizes")
    n = sum(sizes)
    tol = max(100,n)
    def allowed(x,percent):
        return x>0 and abs(100*x-percent*n)<=tol
    hi = (10*n+tol)//100
    mask = (1<<(hi+1))-1
    # Bit t of dp[v] means that (validation=v, test=t) can be attained.
    dp = [1]+[0]*hi
    for s in sizes:
        if s>hi:
            continue
        for v in range(hi,-1,-1):
            dp[v] |= (dp[v]<<s)&mask
            if v>=s:
                dp[v] |= dp[v-s]
    return any(allowed(v,10) and allowed(t,10) and allowed(n-v-t,80) and dp[v]>>t&1
               for v in range(1,hi+1) for t in range(1,hi+1))


def audit(run,out):
    meta,rows = verified(run)
    counts = {}
    for r in rows:
        key = r["crop"],r["panel"],r["method"],r["start"]
        counts.setdefault(key,[]).append(r)
    result = []
    for (crop,j,m,k),q in counts.items():
        with np.load(run/f"{crop}_{j}"/f"{m}_{k}.npz") as f:
            sizes = list(Counter(f["group"]).values())
        valid = sum(r["status"]=="ok" for r in q)
        ok = feasible(sizes)
        if any((int(r["largest"]),int(r["n"]))!=(max(sizes),sum(sizes)) for r in q) or (valid and not ok):
            raise ValueError("Saved groups inconsistent with scores")
        result.append(dict(crop=crop,panel=j,method=m,start=k,n=sum(sizes),largest=max(sizes),
                           feasible=int(ok),attempts=len(q),success=valid))
    out.mkdir(parents=True,exist_ok=False)
    save(out,result,source=meta["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("run","out"):
        p.add_argument("--"+key,type=Path,required=True)
    audit(**vars(p.parse_args()))
