"""Evaluate eligible relations without padding the smaller clade."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from coding import kernel, methods
from coding_qc import check
from compara import locus
from expression import assignment, SEEDS
from intervention import evaluate,verified
from mixed_graph import pairs
from zsv import save


def validate(rows):
    if not rows or len(set(r["gene"] for r in rows))!=len(rows):
        raise ValueError("Empty cohort or gene reuse")
    keys = [(r["kind"],r["panel"],r["family"],r["external"]) for r in rows]
    if set(Counter(keys).values())!={2} or len(set(keys))!=len(set(k[2] for k in keys)):
        raise ValueError("Mixed external status or repeated family")
    for kind in sorted(set(k[0] for k in keys)):
        n=Counter(int(p) for t,p,f,e in set(keys) if t==kind)
        if set(n)!=set(range(5)) or len(set(n.values()))!=1 or n[0]<25:
            raise ValueError("Insufficient independent panels")
        for j in range(5):
            q=[r for r in rows if r["kind"]==kind and int(r["panel"])==j]
            if 5*sum(int(r["external"]) for r in q)!=len(q):
                raise ValueError("Wrong external share")
            yield kind,j,q


def panel(kind,j,rows,d):
    from Bio.Seq import Seq
    d.mkdir()
    rng=np.random.default_rng([1464,j,int(kind=="paralog")])
    rec=[rows[i] for i in rng.permutation(len(rows))]
    dna=[r["dna"] for r in rec]
    aa=[str(Seq(s).translate()) for s in dna]
    if aa!=[r["aa"] for r in rec]:
        raise ValueError("Changed protein")
    family=np.array([r["family"] for r in rec])
    dev=[i for i,r in enumerate(rec) if int(r["external"])==0]
    codes={k:rng.integers(2,size=64) for k in sorted(set(family))}
    y=np.stack([codes[k] for k in family])
    gc=np.array([sum(b in "GC" for b in s[2::3])/100 for s in dna])
    distal=np.array([float(r["gc3"]) for r in rec])
    gram=kernel(aa)
    np.savez_compressed(d/"truth.npz",gene=[r["gene"] for r in rec],dev=dev,code=y,gc3=distal,visible=gc)
    chrom={k:locus(rec[i])[0] for k,i in enumerate(dev)}
    for m,g,t in methods([dna[i] for i in dev],[aa[i] for i in dev],dict(enumerate(family[dev])),d,chrom,True):
        group=[g[i] for i in range(len(dev))]
        pair=pairs(family[dev],group)
        saved=[]
        for seed in SEEDS:
            roles,info=assignment(g,seed,dev,dna,family)
            row=dict(kind=kind,panel=j,method=m,seed=seed,seconds=t,**pair,**info)
            if roles is None:
                yield row
                continue
            if np.any((roles=="zsv")!=[bool(int(r["external"])) for r in rec]):
                raise ValueError("External drift")
            tr=np.flatnonzero(roles=="train")
            block=dict(seed=seed,roles=roles)
            for name,pred,scores in evaluate(gram,gc,y,distal,roles,tr):
                if name=="aa_ridge":
                    row.update(check(y,pred,distal,roles))
                    row.update(scores)
                else:
                    row.update({name+"_"+k:v for k,v in scores.items()})
                block[name]=pred
            saved.append(block)
            yield row
        np.savez_compressed(d/f"{m}.npz",group=group,**{k:np.stack([b[k] for b in saved]) for k in (saved[0] if saved else {})})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    meta,rows=verified(a.source)
    result=[]
    a.out.mkdir(parents=True,exist_ok=False)
    for kind,j,q in validate(rows):
        result.extend(panel(kind,j,q,a.out/f"{kind}_{j}"))
        print(kind,j,len(result),flush=True)
    save(a.out,result,source=meta["scores_sha256"],seeds=list(SEEDS))
