"""Evaluate RNA measurements on frozen families without test or external selection."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from coding import kernel, methods
from compara import locus
from controls import macro_f1
from intervention import verified
from quota import allocate_checked
from reassign import canonical
from zsv import integrity, save

ROLES = ("train","val","test","zsv")
SEEDS = range(144100,144120)


def gram(dna, aa):
    def cosine(strings, vocab):
        x = np.array([[s.count(a) for a in vocab] for s in strings],float)
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        return x @ x.T
    if aa is None:
        from tss import promoter_gram
        return promoter_gram(dna)
    g = kernel(aa)
    return g,(g+cosine(aa,"ACDEFGHIKLMNPQRSTVWY")+cosine(dna,"ACGT"))/3


def fit(grams, species, train, y, code):
    tri,g = grams
    if set(species[train])!={0,1}:
        raise ValueError("Both species required for intercepts")
    mean = np.stack([y[train[species[train]==s]].mean(0) for s in (0,1)])[species]
    def ridge(x,target,penalty):
        a = x[np.ix_(train,train)]+penalty*np.eye(len(train))
        return x[:,train] @ np.linalg.solve(a,target)
    nn = train[tri[:,train].argmax(1)]
    return dict(mean=mean, nn=y[nn], ridge=mean+ridge(g,y[train]-mean[train],.5),
                code=(ridge(tri,2*code[train]-1,.05)>0).astype(int))


def decomposition(error):
    abundance = error.mean(1,keepdims=True)
    return np.mean(error**2),np.mean(abundance**2),np.mean((error-abundance)**2)


def assignment(groups,seed,dev,dna,family):
    if set(groups)!=set(range(len(dev))):
        raise ValueError("Missing groups")
    g = canonical([groups[i] for i in range(len(dev))])
    split,info = allocate_checked(g,seed)
    if not split:
        return None,info
    roles = np.full(len(dna),"zsv",dtype="U5")
    roles[dev] = [split[i] for i in range(len(dev))]
    if len(set(zip(g.values(),roles[dev])))!=len(set(g.values())):
        raise ValueError("Group crossed a boundary")
    check = integrity(dict(enumerate(dna)),dict(enumerate(family)),dict(enumerate(roles)))
    return roles,info|check


def arrays(rows,crop,j):
    from Bio.Seq import Seq
    rows = [r for r in rows if int(r["panel"])==j]
    rng = np.random.default_rng(144600+j)
    rec = [rows[i] for i in rng.permutation(len(rows))]
    dna = [r[crop] for r in rec]
    aa = None if crop=="promoter" else [str(Seq(s).translate()) for s in dna]
    family = np.array([r["family"] for r in rec])
    sp = np.array([int(r["species"]=="mus_musculus") for r in rec])
    dev = [i for i,r in enumerate(rec) if int(r["external"])==0]
    if (set(Counter(family).values())!={2} or (crop!="promoter" and len(dev)*5!=4*len(rec))
        or len(set(zip(family,sp)))!=len(rec) or any(len(s)!=300 for s in dna)):
        raise ValueError("Invalid pair contract")
    c = {k:rng.integers(0,2,64) for k in sorted(set(family))}
    code = np.stack([c[k] for k in family])
    y,z = (np.array([[float(r[tag+str(i)]) for i in range(8)] for r in rec]) for tag in "yz")
    return rec,dna,aa,sp,family,dev,code,y,z


def evaluate(roles,pred,y,z,code):
    result = {}
    for role in ROLES:
        i = roles==role
        result[f"code_{role}"] = macro_f1(code[i],pred["code"][i],2)
        for tag,target in (("primary",y),("replica",z)):
            for name in ("mean","nn","ridge"):
                for task,v in zip(("rna","level","profile"),decomposition(pred[name][i]-target[i])):
                    result[f"{tag}_{name}_{task}_{role}"] = v
    for key in list(result):
        if key.endswith("_val"):
            k = key[:-4]
            result[k+"_gap"] = (1 if k=="code" else -1)*(result[key]-result[k+"_zsv"])
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Nonfinite score")
    return result


def base_groups(seq,aa,rows,dest,inputs):
    chrom = {j:locus(r)[0] for j,r in enumerate(rows)}
    oracle = {j:r["family"] for j,r in enumerate(rows)}
    for method,g,elapsed in methods(seq,aa,oracle,dest,chrom):
        yield method,0,g,elapsed

def run(source,inputs,out,factory=base_groups):
    meta,rows = verified(source)
    out.mkdir(parents=True,exist_ok=False)
    results = []
    for crop in (("promoter",) if "promoter" in rows[0] else ("dna","offset")):
        for j in range(5):
            rec,dna,aa,sp,family,dev,code,y,z = arrays(rows,crop,j)
            grams = gram(dna,aa)
            dest = out/f"{crop}_{j}"
            dest.mkdir()
            np.savez_compressed(dest/"truth.npz",gene=[r["gene"] for r in rec],dev=dev,code=code,y=y,z=z)
            for name,start,groups,elapsed in factory([dna[i] for i in dev],None if aa is None else [aa[i] for i in dev],
                                                    [rec[i] for i in dev],dest,inputs):
                stored = []
                for seed in SEEDS:
                    roles,info = assignment(groups,seed,dev,dna,family)
                    row = dict(crop=crop,panel=j,method=name,start=start,seed=seed,group_time=elapsed,**info)
                    if roles is None:
                        results.append(row)
                        continue
                    tr = np.flatnonzero(roles=="train")
                    if len(set(sp[tr]))<2:
                        results.append(row|dict(status="infeasible",reason="species"))
                        continue
                    t = time.perf_counter()
                    pred = fit(grams,sp,tr,y,code)
                    row["fit_time"] = time.perf_counter()-t
                    row.update(evaluate(roles,pred,y,z,code))
                    results.append(row)
                    stored.append(dict(roles=roles,seed=seed,**pred))
                np.savez_compressed(dest/f"{name}_{start}.npz",group=[str(groups[i]) for i in range(len(dev))],
                                    **{k:np.stack([r[k] for r in stored]) for k in (stored[0] if stored else {})})
            print(crop,j,len(results),flush=True)
    save(out,results,source=meta["scores_sha256"],seeds=list(SEEDS),protocol="posthoc_tss" if "promoter" in rows[0] else "49c2dc3")


def main(factory=base_groups):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","inputs","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()),factory=factory)


if __name__=="__main__":
    main()
