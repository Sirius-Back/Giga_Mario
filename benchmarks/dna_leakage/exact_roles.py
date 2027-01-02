"""Find a quota witness when the heuristic fails on a small number of blocks."""
from collections import Counter

import numpy as np

from quota_check import feasible


def exact(groups,seed):
    sizes=Counter(groups)
    n=len(groups)
    if not feasible(list(sizes.values())):
        return None
    tol=max(100,n)
    hi=(10*n+tol)//100
    keys=list(sizes)
    rng=np.random.default_rng(seed)
    rng.shuffle(keys)
    # Store only the first witness for a reachable size pair.
    found={(0,0):((),())}
    for key in keys:
        w=sizes[key]
        if w>hi:
            continue
        for (v,t),(a,b) in list(found.items()):
            if v+w<=hi:
                found.setdefault((v+w,t),(a+(key,),b))
            if t+w<=hi:
                found.setdefault((v,t+w),(a,b+(key,)))
    candidates=[]
    for (v,t),(a,b) in found.items():
        err=[abs(100*z-p*n) for z,p in ((v,10),(t,10),(n-v-t,80))]
        if min(v,t,n-v-t)>0 and max(err)<=tol:
            candidates.append((sum(x*x for x in err),rng.random(),a,b))
    _,_,a,b=min(candidates)
    roles={k:"val" if k in a else "test" if k in b else "train" for k in keys}
    return np.array([roles[k] for k in groups])
