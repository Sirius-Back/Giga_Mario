"""Audit how a changing source baseline affects skill comparisons on archived NT-v2 draws."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from intergenic_repeats import write
from quantitative_grid import ARMS, GROUPS, SOURCES, check_windows, locked, plan
from refit_ledger import require, linked, SLOTS
from tissue_data import ASSAYS, TISSUES
from zsv import save

INPUT = "3b386521a5bade5b00caf802e130419cd6c167b2cdb989981588a7c4061859ca"
METHODS = ("hf_w7_t25","family")
KEY = ("source","assay","tissue","arch","slot","stage","mode")


def decompose(h,f,a,b,c):
    """HF skill minus family skill. Positive means lower relative error for HF."""
    require(np.isfinite([h,f,a,b,c]).all() and min(a,b,c)>0 and min(h,f)>=0, "Invalid losses")
    raw=f-h
    effect=.5*raw*(1/a+1/b)
    scale=.5*(h+f)*(1/b-1/a)
    original=f/b-h/a
    require(abs(original-effect-scale)<1e-10, "Invalid decomposition")
    return dict(raw=raw,original=original,loss_component=effect,scale_component=scale,
                pooled=2*raw/(a+b),calibrated=raw/c,
                reversal=int(raw*original<0))


def independent(indices,blocked,groups):
    seen=set(groups[blocked])
    kept=[]
    for i in sorted(indices):
        if groups[i] not in seen:
            kept.append(int(i))
            seen.add(groups[i])
    require(len(kept)>0,"No disjoint calibration groups")
    return np.array(kept)


def calibration(cohort,sp):
    rows,data,groups=cohort[:3]
    get=lambda k:data[sp+"_"+k]
    ids=get("chrom")
    require(all(rows[i]["species"]==sp and rows[i]["chrom"]=="chr1" and
                rows[i]["role"] in ("source","reserve") for i in ids),"Unexpected calibration source")
    used={k:get(k) for k in ("source_val","val","test","zsv")}
    used["train"]=np.unique(np.concatenate([get(k) for k in ARMS]))
    idx=independent(ids,np.concatenate(list(used.values())),groups)
    check_windows(rows,dict(used,calibration=idx))
    return len(ids),idx


def nulls(cohort):
    rows=cohort[0]
    def labels(indices,a):
        return np.array([[int(rows[i][a+"_"+t]) for t in TISSUES] for i in indices],dtype=float)
    cal={s:calibration(cohort,s) for s in SOURCES}
    output={}
    for slot in SLOTS:
        for tag,q in plan(cohort,slot):
            s,m=tag["source"],tag["method"]
            if m not in METHODS:
                continue
            n,ids=cal[s]
            for a in ASSAYS:
                train=labels(q["train"],a).mean(0)
                val=labels(q["source_val"],a)
                ref=labels(ids,a).mean(0)
                own=np.square(val-train).mean(0)
                shared=np.square(val-ref).mean(0)
                for j,t in enumerate((*TISSUES,"macro")):
                    def take(v):
                        return float(v.mean() if t=="macro" else v[j])
                    output[s,m,str(slot),a,t]=dict(available=n,n=len(ids),p_train=take(train),
                        p_val=take(val.mean(0)),p_cal=take(ref),own=take(own),shared=take(shared))
    return output


def compare(pair,anchors):
    h,f=[pair[m] for m in METHODS]
    a,b=[anchors[m] for m in METHODS]
    for k in ("p_cal","p_val","shared","n","available"):
        require(a[k]==b[k],"Changed common reference")
    for r,ref in ((h,a),(f,b)):
        require(abs(float(r["source_null"])-ref["own"])<1e-10,"Inconsistent baseline")
    p,q=float(h["source_loss"]),float(f["source_loss"])
    d=decompose(p,q,a["own"],b["own"],a["shared"])
    require(abs(d["original"]-float(h["skill"])+float(f["skill"]))<1e-10,"Changed source skill")
    # Keep learning criteria fixed. External performance never enters.
    ok=all(int(r[k]) for r in (h,f) for k in ("train","source_val","val","test"))
    return dict(learned=int(ok),available=a["available"],n=a["n"],p_cal=a["p_cal"],
                p_val=a["p_val"],p_hf=a["p_train"],p_family=b["p_train"],
                loss_hf=p,loss_family=q,null_hf=a["own"],null_family=b["own"],
                null_cal=a["shared"],**d)


def run(root,mapping,reference,gates,out):
    cohort=locked(root,mapping,reference)
    refs=nulls(cohort)
    groups=defaultdict(dict)
    for r in linked(gates/"arms.tsv",INPUT,22400):
        if r["endpoint"]!="binary":
            continue
        key=tuple(r[k] for k in KEY)
        m=r["method"]
        require(m in METHODS and m not in groups[key],"Unexpected arm")
        groups[key][m]=r
    require(len(groups)==3520, "Missing binary pair")
    scores=[]
    for key,pair in sorted(groups.items()):
        s,a,t,_,slot,_,_=key
        anchors={m:refs[s,m,slot,a,t] for m in METHODS}
        scores.append(dict(zip(KEY,key),**compare(pair,anchors)))
    out.mkdir()
    details=[dict(source=s,index=int(i),group=cohort[2][i]) for s in SOURCES
             for i in calibration(cohort,s)[1]]
    save(out,scores,graph=GROUPS,reference=cohort[-1],gates=INPUT,
         calibration=write(out/"calibration.tsv",details),
         note="Source-only chromosome diagnostic on archived draws. No change to eligibility or training.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","gates","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
