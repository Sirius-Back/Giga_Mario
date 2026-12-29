"""Descriptive depth reference for divergence between two measured histograms."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import gammaln, rel_entr

from frozen_tissue import COHORT, EXTERNAL, load
from intervention import verified
from profile_panel import LOCK, check_record, roster, sha
from quantitative_metrics import STRATA, divergence, mean_or_nan
from zsv import save


def bin_reference(n,m,c):
    """Mean contribution of a single bin, conditional on both depths and its pooled mass."""
    # Conditional on c, the mass assigned to library A is hypergeometric.
    # The unnormalized probability is choose(n,x) choose(m,c-x).
    low=np.maximum(0,c-m)
    size=np.minimum(c,n)-low+1
    start=np.cumsum(size)-size
    idx=np.repeat(np.arange(len(n)),size)
    x=low[idx]+np.arange(len(idx))-start[idx]
    y=c[idx]-x
    logw=-(gammaln(x+1)+gammaln(n[idx]-x+1)+gammaln(y+1)+gammaln(m[idx]-y+1))
    w=np.exp(logw-np.maximum.reduceat(logw,start)[idx])
    p=x/n[idx]
    q=y/m[idx]
    z=(p+q)*.5
    term=(rel_entr(p,z)+rel_entr(q,z))*.5
    return np.add.reduceat(w*term,start)/np.add.reduceat(w,start)


def conditional(a,b):
    """Return scores for covered windows only, retaining the original order."""
    a,b=np.asarray(a),np.asarray(b)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=60:
        raise ValueError("Expected matched 60-bin count histograms")
    for x in (a,b):
        if x.dtype.kind not in "iu" or np.any(x<0) or np.any(x>np.iinfo(np.int32).max):
            raise ValueError("Invalid bin count")
    a,b=a.astype(np.int64),b.astype(np.int64)
    depth=np.minimum(a.sum(1),b.sum(1))
    keep=depth>0
    a,b=a[keep],b[keep]
    n,m=a.sum(1),b.sum(1)
    observed=divergence(a/n[:,None],b/m[:,None])
    pooled=a+b
    i,j=np.nonzero(pooled)
    reference=np.zeros(len(n))
    # Bound temporary allocation by the number of possible bin counts.
    c=pooled[i,j]
    cost=np.cumsum(c+1)
    first=0
    while first<len(i):
        base=cost[first-1] if first else 0
        stop=max(first+1,int(np.searchsorted(cost,base+250000,side="right")))
        block=slice(first,stop)
        u=i[block]
        values=bin_reference(n[u],m[u],c[block])
        np.add.at(reference,u,values)
        first=stop
    if not np.all(np.isfinite(reference)&(reference>=-1e-12)&(reference<=np.log(2)+1e-12)):
        raise ValueError("Invalid conditional divergence")
    return depth[keep],observed,reference


def summarize(row,a,b):
    d,obs,ref=conditional(a,b)
    if len(d)!=int(row["both"]) or len(a)!=int(row["n"]):
        raise ValueError("Changed coverage")
    masks=(d>0,d<10,(d>=10)&(d<20),d>=20)
    for name,mask in zip(("all",*STRATA),masks):
        key="shape_js" if name=="all" else name+"_js"
        n=int(mask.sum())
        if name!="all" and n!=int(row[name+"_n"]):
            raise ValueError("Changed stratum")
        observed=mean_or_nan(obs[mask])
        np.testing.assert_allclose(observed,float(row[key]),atol=1e-12,rtol=0,equal_nan=True)
        yield dict(**{k:row[k] for k in ("species","assay","tissue","first","second","qc","experiment")},
                   stratum=name,windows=len(a),both=len(d),n=n,observed_js=observed,
                   expected_js=mean_or_nan(ref[mask]),difference=mean_or_nan(obs[mask]-ref[mask]))


def run(root,profiles,targets,replicates,out):
    if out.exists():
        raise FileExistsError(out)
    tm,inventory=verified(targets)
    rm,rows=verified(replicates)
    if (tm["partial"] or tm["missing"] or tm["source"]!=sha(LOCK)
            or tm["target_sha256"]!=sha(targets/"targets.npz")
            or rm["source"]!=tm["scores_sha256"] or rm["target_sha256"]!=tm["target_sha256"]
            or any((meta["cohort"],meta["external"])!=(COHORT,EXTERNAL) for meta in (tm,rm))):
        raise ValueError("Mismatched or incomplete measurements")
    registered={r["file"]:r for r in roster()}
    recorded={r["file"]:r for r in inventory}
    if set(registered)!=set(recorded) or len(inventory)!=len(registered):
        raise ValueError("Unexpected library inventory")
    groups={}
    for file,r in registered.items():
        groups.setdefault((r["species"],r["assay"],r["tissue"]),[]).append(file)
    pairs={tuple(sorted(p)) for files in groups.values() for p in combinations(files,2)}
    singles={v[0] for v in groups.values() if len(v)==1}
    cohort,_=load(root)
    results=[]
    for row in rows:
        first,second=row["first"],row["second"]
        tag=row["species"],row["assay"],row["tissue"]
        if first not in groups[tag]:
            raise ValueError("Mislabeled library")
        if row["status"]=="single" and not second and first in singles:
            singles.remove(first)
            continue
        key=tuple(sorted((first,second)))
        if row["status"]!="pair" or key not in pairs:
            raise ValueError("Unknown or repeated pair")
        pairs.remove(key)
        ids=np.asarray([i for i,r in enumerate(cohort) if r["species"]==row["species"]])
        data=[]
        for file in key:
            details=registered[file]
            if any(row[k]!=details[k] for k in ("experiment","qc","analysis")):
                raise ValueError("Replicate provenance mismatch")
            info,counts=check_record(profiles/file,details,ids)
            if info["sha"]!=recorded[file]["sha"]:
                raise ValueError("Changed count array")
            data.append(counts.reshape(len(ids),30,10,2).sum(2).reshape(len(ids),60))
        results.extend(summarize(row,*data))
    if pairs or singles or len(results)!=52:
        raise ValueError("Incomplete paired reference")
    out.mkdir()
    save(out,results,replicates=rm["scores_sha256"],targets=tm["target_sha256"],
         units="nats, per-window arithmetic mean for each pair and coverage group",
         interpretation="Conditional exchangeability of individual ends. Descriptive only.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","profiles","targets","replicates","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
