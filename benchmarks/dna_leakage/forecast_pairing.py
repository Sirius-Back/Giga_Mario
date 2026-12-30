"""Account for mean shifts and pairing in saved quantitative and binary forecasts."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import xlogy

from intervention import verified
from nt_transfer_audit import ASSAYS, TISSUES
from profile_panel import CHANNELS, sha
from quantitative_contrasts import BASE, STAGES, same
from quantitative_fit import ARCHS, MODES, membership
from quantitative_grid import GROUPS, SOURCES, locked, panel, plan
from quantitative_metrics import EVALUATION, divergence, probability
from refit_ledger import SLOTS, linked, require, verify_series
from zsv import save

LEDGER="7216a382f15414f3b408326f702bc5365f67dda1b9a2fb918643b873ac9f9e89"
ARMS=(BASE,"family")
PARTS=("all","hf_exposed","hf_unexposed")
FIELDS=("observed","null","constant","crossed","mean_gain","spread_cost","pairing_gain","net","total")


def crossed_shape(y,p):
    """Mean JS over all ordered pairs, including the diagonal, with multiplicity."""
    # JS is the entropy of the midpoint minus the average endpoint entropy.
    v=.5*(xlogy(y,y).sum()+xlogy(p,p).sum())/len(y)
    for a,b in zip(y.T,p.T):
        vals,mass=np.unique(a,return_counts=True)
        mid=(vals[:,None]+b[None,:])*.5
        v-=mass @ xlogy(mid,mid).sum(1)/len(y)**2
    return float(v)


def decompose(y,p,c):
    y,p,c=map(lambda a:np.asarray(a,dtype=float),(y,p,c))
    if (y.shape!=p.shape or y.ndim not in (1,2) or c.shape!=y.shape[1:] or
            any(not np.isfinite(a).all() for a in (y,p,c))):
        raise ValueError("Incompatible predictions or reference")
    if not len(y):
        return dict.fromkeys(FIELDS,np.nan)
    mu=p.mean(0)
    if y.ndim==1:
        obs=np.square(y-p).mean()
        null=np.square(y-c).mean()
        constant=np.square(y-mu).mean()
        paired=2*np.mean((y-y.mean())*(p-mu))
        crossed=constant+np.var(p)
        same(crossed-obs,paired)
    else:
        for a in (y,p,c):
            probability(a,1.)
        obs=divergence(y,p).mean()
        null=divergence(y,c).mean()
        constant=divergence(y,mu).mean()
        crossed=crossed_shape(y,p)
    require(crossed>=constant-1e-10,"Negative convexity residual")
    return dict(observed=obs,null=null,constant=constant,crossed=crossed,
                mean_gain=null-constant,spread_cost=crossed-constant,
                pairing_gain=crossed-obs,net=constant-obs,total=null-obs)


def groups(q,hf,blocks,method):
    """Use the same reference subsets in both arms. Never redefine the queries."""
    exposures={}
    for role in EVALUATION:
        np.testing.assert_array_equal(q[role],hf[role])
        ids=blocks[q[role]]
        ref=np.isin(ids,blocks[hf["train"]])
        actual=np.isin(ids,blocks[q["train"]])
        if (role=="zsv" and (ref.any() or actual.any())) or (method=="family" and actual.any()):
            raise ValueError("Unexpected relative")
        if method==BASE and not np.array_equal(ref,actual):
            raise ValueError("Different ordinary exposure")
        exposures[role]=(ids,ref,actual)
    return exposures


def estimates(y,p,mask,q,local,exposure,r,meta):
    tr=q["train"]
    cover=tr[mask[tr]]
    require(len(cover)>0,"Empty training reference")
    c=y[cover].mean(0)
    for role in EVALUATION:
        idx=q[role]
        ids,ref,actual=exposure[role]
        pred=p[local[role]]
        for part in PARTS[:1] if role=="zsv" else PARTS:
            use=mask[idx].copy()
            if part!="all":
                use &= ref if part=="hf_exposed" else ~ref
            values=decompose(y[idx[use]],pred[use],c)
            if part=="all":
                same(r[role],values["observed"])
                same(r[role+"_null"],values["null"])
                if meta["endpoint"]!="binary":
                    same(r[role+"_n"],use.sum())
            yield dict(meta,role=role,part=part,n=int(use.sum()),groups=len(set(ids[use])),
                       kin=int(actual[use].sum()),vt=int(r["vt"]),epoch=int(r["epoch"]),**values)


def scores(folder,ref):
    nt=folder/"audit"
    info,_=verified(nt)
    require(info["scores_sha256"]==ref["nt"],"NT audit changed")
    return linked(nt/"tissues.tsv",info["files"]["tissues.tsv"],256)


def quantitative_scores(base,ref):
    contrasts=base/"contrasts"
    m,_=verified(contrasts)
    require(m["scores_sha256"]==ref["contrasts"],"Quantitative audit changed")
    return m,linked(contrasts/"observed.tsv",m["observed"],2560)


def slot_rows(nt_root,quant,cohort,targets,records,slot):
    ref=next(r for r in records if r["slot"]==slot)
    nt=nt_root/f"slot_{slot}"
    base=quant/f"slot_{slot}"
    m,table=quantitative_scores(base,ref)
    obs=[r for r in table
         if r["stratum"]=="all" and r["method"] in ARMS]
    for r in scores(nt,ref):
        r.update(arch="nt_tuned" if int(r["tune"]) else "nt_frozen",endpoint="binary")
        require(r["origin"]=="pretrained","Unexpected initialization")
        obs.append(r)
    columns=("source","method","arch","mode","assay","tissue","endpoint","stage")
    index={tuple(r[k] for k in columns):r for r in obs}
    require(len(index)==len(obs)==768,"Incomplete or repeated forecasts")
    rows,_,blocks,_,_=cohort
    binary=np.asarray([[int(r[ch]) for ch in CHANNELS] for r in rows],dtype=float)
    level,profile,ends=targets
    all_rows=np.ones(len(rows),dtype=bool)
    plans=plan(cohort,slot)
    anchors={t["source"]:q for t,q in plans if t["method"]==BASE}
    for tag,q in plans:
        sp,method=tag["source"],tag["method"]
        if method not in ARMS:
            continue
        found,=[r for r in records if r["slot"]==slot and (r["source"],r["method"])==(sp,method)]
        require(all(str(found[k])==str(v) for k,v in tag.items()),"Changed assignment")
        exposure=groups(q,anchors[sp],blocks,method)
        ids,local=membership(q,len(rows))
        for arch in (*ARCHS,"nt_frozen","nt_tuned"):
            is_nt=arch.startswith("nt_")
            if not is_nt:
                cell=base/"cells"/"_".join((sp,method,arch))
                train,outputs=verified(cell)
                replay,_=verified(base/"replays"/cell.name)
                require(m["replays"][cell.name]==replay["scores_sha256"] and
                        replay["fit_scores"]==train["scores_sha256"],"Changed quantitative fit")
            for mode in MODES:
                if is_nt:
                    folder=nt/("transfer_"+sp)/f"pretrained_{method}_{mode}_{int(arch=='nt_tuned')}"
                    state,_=verified(folder)
                    receipts={state["files"]["predictions.npz"]}
                else:
                    folder=cell/mode
                    receipts={v["predictions"] for v in outputs if v["mode"]==mode}
                path=folder/"predictions.npz"
                require(receipts=={sha(path)},"Forecast file differs")
                with np.load(path,allow_pickle=False) as f:
                    np.testing.assert_array_equal(ids,f["ids"])
                    for name,ix in local.items():
                        np.testing.assert_array_equal(ix,f[name])
                    for j,ch in enumerate(CHANNELS):
                        assay,tissue=ch.split("_")
                        if mode not in (assay,"shared"):
                            continue
                        for ep,stage in product(("binary",) if is_nt else ("level","shape"),STAGES):
                            key=(sp,method,arch,mode,assay,tissue,ep,stage)
                            r=index.pop(key)
                            require(r["assignment"]==tag["assignment"] and int(r["slot"])==slot and
                                    r.get("available","1")=="1","Inconsistent saved row")
                            if is_nt:
                                p=f[assay+"_"+stage][:,TISSUES.index(tissue)]
                                y,mask=binary[:,j],all_rows
                            else:
                                p=f[ch+"_"+ep+"_"+stage]
                                y,mask=(profile[:,j],ends[:,j]>0) if ep=="shape" else (level[:,j],all_rows)
                            meta=dict(slot=slot,**dict(zip(columns,key)))
                            yield from estimates(y,np.asarray(p,float),mask,q,local,exposure,r,meta)
    require(not index,"Unused scores")


def run(root,mapping,reference,targets,ledger,nt,quantitative,out,slot=None):
    if out.exists():
        raise FileExistsError(out)
    info,records=verified(ledger)
    require(info["scores_sha256"]==LEDGER and info["graph"]==GROUPS,"Changed ledger")
    for r in records:
        r["slot"]=int(r["slot"])
    verify_series(records)
    cohort=locked(root,mapping,reference)
    targets,digest=panel(targets)
    require(digest==info["targets"] and cohort[-1]==info["assignment_source"],"Changed cohort")
    targets=tuple(np.asarray(v,float) for v in targets)
    slots=list(SLOTS) if slot is None else [slot]
    result=[]
    for i in slots:
        require(i in SLOTS,"Unregistered slot")
        data=list(slot_rows(nt,quantitative,cohort,targets,records,i))
        require(len(data)==768*7,"Unexpected output count")
        result.extend(data)
        print(i,len(data),flush=True)
    out.mkdir()
    save(out,result,ledger=LEDGER,slots=slots,targets=digest,
         note="Fixed forecasts. hf_exposed refers to the same records in both arms. No permutation inference.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","mapping","reference","targets","ledger","nt","quantitative","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--slot",type=int)
    run(**vars(p.parse_args()))
