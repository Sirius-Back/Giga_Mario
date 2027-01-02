"""Replicate QC for locked quantitative readouts. QC cannot change the evaluated tracks."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from frozen_tissue import COHORT, EXTERNAL, load
from intervention import verified
from profile_panel import CHANNELS, LOCK, DEFINITION, aggregate, check_record, roster, sha
from quantitative_metrics import divergence, mean_or_nan, spearman
from zsv import save


def agreement(x,y):
    """Include zeros for level, require signal in both libraries for shape."""
    a,p,n=x
    b,q,m=y
    if n.shape!=m.shape or not len(n) or p.shape!=q.shape or p.shape!=(len(n),60):
        raise ValueError("Mismatched paired profile dimensions")
    together=np.minimum(n,m)
    covered=together>0
    union=np.maximum(n,m)>0
    js=divergence(p[covered],q[covered])
    result=dict(n=len(n),both=int(covered.sum()),either=int(union.sum()),
                jaccard=float(covered.sum()/union.sum()) if union.any() else np.nan,
                level_spearman=spearman(a,b),level_mse=float(np.mean((a-b)**2)),
                shape_js=mean_or_nan(js))
    smaller=together[covered]
    for name,mask in (("1_9",smaller<10),("10_19",(smaller>=10)&(smaller<20)),("20_plus",smaller>=20)):
        result[name+"_n"]=int(mask.sum())
        result[name+"_js"]=mean_or_nan(js[mask])
    return result


def compare(sources,values):
    sources=sorted(sources,key=lambda r:int(r["rep"]))
    if not sources or len({r["file"] for r in sources})!=len(sources) or len({r["rep"] for r in sources})!=len(sources):
        raise ValueError("Missing or repeated replicate")
    keys=("species","assay","tissue","peak","experiment","analysis","assembly","qc")
    if len({tuple(r[k] for k in keys) for r in sources})!=1:
        raise ValueError("Replicates belong to different analyses")
    tag={k:sources[0][k] for k in keys}
    tag["libraries"]=len(sources)
    if len(sources)==1:
        r=sources[0]
        yield dict(**tag,first=r["file"],second="",rep_a=r["rep"],rep_b="",status="single",
                   n=len(values[r["file"]][0]),both="",either="",jaccard="",level_spearman="",
                   level_mse="",shape_js="",**{s+"_"+v:"" for s in ("1_9","10_19","20_plus") for v in ("n","js")})
        return
    for a,b in combinations(sources,2):
        metrics=agreement(values[a["file"]],values[b["file"]])
        yield dict(**tag,first=a["file"],second=b["file"],rep_a=a["rep"],rep_b=b["rep"],status="pair",**metrics)


def run(root,profiles,targets,out):
    if out.exists():
        raise FileExistsError(out)
    meta,inventory=verified(targets)
    if (meta["partial"] or meta["missing"] or meta["source"]!=sha(LOCK)
            or meta["cohort"]!=COHORT or meta["external"]!=EXTERNAL or meta["channels"]!=CHANNELS
            or meta["definition"]!=DEFINITION or sha(targets/"targets.npz")!=meta["target_sha256"]):
        raise ValueError("Require complete locked targets")
    by_file={r["file"]:r for r in inventory}
    sources=roster()
    if len(inventory)!=len(sources) or set(by_file)!={r["file"] for r in sources}:
        raise ValueError("Library roster mismatch")
    rows,_=load(root)
    groups=defaultdict(list)
    for r in sources:
        groups[r["species"],r["assay"],r["tissue"]].append(r)
    results=[]
    for (sp,_,_),reps in sorted(groups.items()):
        idx=np.array([i for i,r in enumerate(rows) if r["species"]==sp])
        values={}
        for r in reps:
            f=r["file"]
            info,data=check_record(profiles/f,r,idx)
            if any(by_file[f][k]!=v for k,v in info.items()):
                raise ValueError("Changed inputs after target assembly")
            values[f]=aggregate([data],[int(info["mapped"])])
        results.extend(compare(reps,values))
    if len(results)!=18 or sum(r["status"]=="pair" for r in results)!=13:
        raise ValueError("Incomplete pair inventory")
    out.mkdir()
    save(out,results,cohort=COHORT,external=EXTERNAL,source=meta["scores_sha256"],
         target_sha256=meta["target_sha256"],scope="All original promoters by species. QC only.",
         strata="Minimum raw coverage of the two libraries among windows covered in both.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","profiles","targets","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
