"""Frozen tandem-repeat sensitivity on fresh synthetic families."""
import argparse
from pathlib import Path
import re
import time

import numpy as np

from controls import macro_f1
from expression import assignment
from mixed_graph import sample,pairs
from rna_graph import features
from stress import hashfrag
from zsv import metrics,save


def mask(seq):
    # Mark all exact tandem runs with at least four units and 24 bases.
    masked = list(seq)
    for k in range(1,13):
        pattern = r"(?=(([ACGT]{%d})\2{%d,}))"%(k,max(4,(23+k)//k)-1)
        for hit in re.finditer(pattern,seq):
            a,b = hit.span(1)
            masked[a:b] = "N"*(b-a)
    return "".join(masked)


def panel(seed,out):
    d = out/str(seed)
    d.mkdir()
    dna,family,y,dev = sample("complex",seed)
    x = features(dna)
    sim = x@x.T
    np.savez_compressed(d/"panel.npz",dna=dna,family=family,y=y,dev=dev)
    for arm in ("raw","masked"):
        seq = [dna[i] if arm=="raw" else mask(dna[i]) for i in dev]
        count = sum(s.count("N") for s in seq)
        for w,limits in ((7,[25,45]),(5,[20])):
            start = time.perf_counter()
            for method,g in hashfrag(d/f"{arm}_{w}",seq,w,limits):
                elapsed = time.perf_counter()-start
                group = [g[i] for i in range(len(dev))]
                pair = pairs(family[dev],group)
                for s in range(5):
                    roles,info = assignment(g,seed*10+s,dev,dna,family)
                    row = dict(panel=seed,method=method,arm=arm,rep=s,masked=count,
                               seconds=elapsed,**pair,**info)
                    if roles is None:
                        yield row
                        continue
                    tr = np.flatnonzero(roles=="train")
                    nn = tr[sim[:,tr].argmax(1)]
                    score = metrics(*(macro_f1(y[roles==r],y[nn[roles==r]],2) for r in ("train","val","test","zsv")))
                    np.savez_compressed(d/f"{method}_{arm}_{s}.npz",roles=roles,group=group,nn=nn)
                    yield row|score


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    result = []
    for seed in range(14620,14640):
        result.extend(panel(seed,args.out))
        print(seed,len(result),flush=True)
    save(args.out,result,case="complex",minimum=24,periods=12,units=4)
