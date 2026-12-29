"""Descriptive query-component resampling for the fixed, verified quantitative pilot."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from intervention import verified
from profile_panel import CHANNELS, sha
from quantitative_contrasts import BASE, STAGES, cell_data, same
from quantitative_fit import ARCHS, MODES, membership, select
from quantitative_grid import GROUPS, SOURCES, locked, panel, plan
from quantitative_metrics import EVALUATION, divergence
from quantitative_replay import ENDPOINTS
from zsv import save

DRAWS=1999
SEED=161600
ARMS=(BASE,"family")


def weights(blocks,seed,draws=DRAWS):
    """Sample whole components, preserving dependence and each member's weight."""
    if len(blocks)==0 or draws<1:
        raise ValueError("Empty draw")
    keys,idx=np.unique(blocks,return_inverse=True)
    m=len(keys)
    freq=np.random.default_rng(seed).multinomial(m,np.full(m,1/m),size=draws)
    return np.vstack((np.ones(len(blocks)),freq[:,idx])),m


def estimate(w,loss,covered):
    """The first row is the point estimate. Zero coverage is never a zero loss."""
    if w.shape[1]!=len(covered) or loss.ndim!=2 or len(loss)!=sum(covered):
        raise ValueError("Invalid coverage mask")
    if not np.isfinite(loss).all():
        raise ValueError("Invalid loss")
    sub=np.ascontiguousarray(w[:,covered])
    n=sub.sum(1,keepdims=True)
    return np.divide(sub@loss,n,out=np.full((len(w),loss.shape[1]),np.nan),where=n>0)


def interval(x):
    v=np.asarray(x[1:])
    v=v[np.isfinite(v)]
    lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
    return dict(point=x[0],lo=lo,hi=hi,draws=len(v))


def append(row,key,x):
    row.update({key+"_"+k:v for k,v in interval(x).items()})


def contrast(a,b):
    out={}
    append(out,"delta_zsv",a["zsv"]-b["zsv"])
    for role,key in (("val","gap"),("test","test_gap")):
        x=a["zsv"]-a[role]
        y=b["zsv"]-b[role]
        append(out,"delta_"+key,x-y)
        append(out,"delta_abs_"+key,np.abs(x)-np.abs(y))
    return out


def role_estimates(targets,channel,endpoint,forecast,q,local,draws,record):
    level,profile,ends=targets
    j=CHANNELS.index(channel)
    tr=q["train"]
    covered=ends[tr,j]>0
    null=(level[tr,j].mean() if endpoint=="level" else
          profile[tr[covered],j].mean(0) if covered.any() else None)
    if null is None:
        raise ValueError("Missing pilot training reference")
    result={}
    for role in EVALUATION:
        indices=q[role]
        pred=forecast[local[role]]
        if endpoint=="level":
            mask=np.ones(len(indices),dtype=bool)
            y=level[indices,j]
            values=np.column_stack(((y-pred)**2,(y-null)**2))
        else:
            mask=ends[indices,j]>0
            y=profile[indices[mask],j]
            values=np.column_stack((divergence(y,pred[mask]),divergence(y,null),
                                    divergence(y,np.full(y.shape[1],1/y.shape[1]))))
        w,n=draws[role]
        means=estimate(w,values,mask)
        # Compare with the better of the two shape baselines within each draw.
        for key,v in zip(("","_null","_uniform"),means[0]):
            same(record[role+key],v)
        result[role]=(means[:,0],np.min(means[:,1:],axis=1)-means[:,0],n,int(mask.sum()))
    return result


def collect(base,sp,tag,q,arch,records,targets,draws):
    folder=base/"cells"/"_".join((sp,tag["method"],arch))
    _,files=verified(folder)
    ids,local=membership(q,len(targets[0]))
    for mode in MODES:
        f=folder/mode/"predictions.npz"
        if {r["predictions"] for r in files if r["mode"]==mode}!={sha(f)}:
            raise ValueError("Changed pilot forecasts")
        with np.load(f,allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"],ids)
            for role,ix in local.items():
                np.testing.assert_array_equal(data[role],ix)
            for col,e,s in product(select(mode),ENDPOINTS,STAGES):
                c=CHANNELS[col]
                r=records[c,e,s,mode][0]
                if r["available"]!="1":
                    raise ValueError("Fixed pilot includes all selected and final forecasts")
                forecast=data["_".join((c,e,s))].astype(np.float64)
                scores=role_estimates(targets,c,e,forecast,q,local,draws,r)
                yield (sp,arch,c,e,s,mode),scores


def run(root,mapping,reference,targets,base,out):
    if out.exists():
        raise FileExistsError(out)
    cohort=locked(root,mapping,reference)
    outcomes,digest=panel(targets)
    outcomes=tuple(np.asarray(v,dtype=float) if i<2 else v for i,v in enumerate(outcomes))
    receipt,_=verified(base/"contrasts")
    if receipt["slot"]!=0 or receipt["targets"]!=digest or receipt["assignment_source"]!=cohort[-1]:
        raise ValueError("Wrong pilot")
    grid={}
    plans=plan(cohort,0)
    for i,sp in enumerate(SOURCES):
        ref=next(q for t,q in plans if t["source"]==sp)
        draws={k:weights(cohort[2][ref[k]],SEED+10*i+j) for j,k in enumerate(EVALUATION)}
        for tag,q in plans:
            if tag["source"]!=sp or tag["method"] not in ARMS:
                continue
            for role in EVALUATION:
                np.testing.assert_array_equal(q[role],ref[role])
            for arch in ARCHS:
                rec,meta=cell_data(base,tag,q,arch,outcomes[2],digest,cohort[-1])
                name="_".join((sp,tag["method"],arch))
                if meta["scores_sha256"]!=receipt["replays"][name]:
                    raise ValueError("Wrong replay")
                for key,stats in collect(base,sp,tag,q,arch,rec,outcomes,draws):
                    panel_key=key+(tag["method"],)
                    if panel_key in grid:
                        raise ValueError("Repeated readout")
                    grid[panel_key]=stats
    if len(grid)!=512:
        raise ValueError("Incomplete fixed pilot")
    rows=[]
    for key in sorted({k[:-1] for k in grid}):
        row=dict(zip(("source","arch","channel","endpoint","stage","mode"),key))
        references=[]
        for prefix,arm in zip(("hf","family"),ARMS):
            obs=grid[key+(arm,)]
            references.append({k:obs[k][0] for k in EVALUATION})
            for role,(loss,gain,n,covered) in obs.items():
                for label,count in (("groups",n),("n",covered)):
                    if row.setdefault(role+"_"+label,count)!=count:
                        raise ValueError("Unequal query coverage")
                append(row,prefix+"_"+role+"_gain",gain)
        rows.append(dict(row,**contrast(*references)))
    out.mkdir()
    save(out,rows,draws=DRAWS,seed=SEED,source=receipt["scores_sha256"],graph=GROUPS,targets=digest,
         note="Pointwise percentile ranges over target components conditional on the fitted pilot. No retraining.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","targets","base","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
