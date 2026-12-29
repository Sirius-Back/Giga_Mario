"""On the inspected quantitative pilot, compare query exposure after matching GC and CpG."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from intervention import verified
from nt_transfer import table
from profile_panel import roster, sha
from quantitative_contrasts import cell_data
from quantitative_fit import ARCHS
from quantitative_grid import GROUPS, SOURCES, locked, panel, plan
from quantitative_metrics import EVALUATION, matched
from quantitative_skill import ARMS, DRAWS, append, collect, estimate, weights
from zsv import save

SEED=161900
ROLES=("val","test")


def match(x,exposed):
    """Maximise cardinality before minimising total distance. Order is the locked query order."""
    x=np.asarray(x)
    exposed=np.asarray(exposed)
    if x.shape!=(len(exposed),2) or x.dtype.kind not in "iu" or exposed.dtype.kind!="b":
        raise ValueError("Need GC and CpG counts and a boolean exposure indicator")
    a,b=np.flatnonzero(exposed),np.flatnonzero(~exposed)
    x=x.astype(np.int64)
    gc,cpg=np.moveaxis(np.abs(x[a,None,:]-x[None,b,:]),-1,0)
    penalty=12*len(a)+1
    cost=np.where((gc<=6)&(cpg<=1),gc+6*cpg,penalty*2)
    padded=np.column_stack((cost,np.full((len(a),len(a)),penalty)))
    i,j=linear_sum_assignment(padded)
    keep=j<len(b)
    return np.column_stack((a[i[keep]],b[j[keep]]))


def design(cohort,plans,sp):
    rows,_,blocks,_,_=cohort
    by={tag["method"]:(tag,q) for tag,q in plans if tag["source"]==sp}
    tag,q=by[ARMS[0]]
    family=by[ARMS[1]][1]
    result={}
    selectors={}
    for k in EVALUATION:
        indices=q[k]
        np.testing.assert_array_equal(indices,family[k])
        groups=blocks[indices]
        if len(set(groups))!=len(groups) or set(groups)&set(blocks[family["train"]]):
            raise ValueError("Repeated or family-exposed component")
        kin=np.isin(groups,blocks[q["train"]])
        if kin.sum()!=int(tag[k+"_kin"]):
            raise ValueError("Changed exposure")
        w=np.ones((1,len(indices)))
        if k in ROLES:
            x=np.array([(s.count("G")+s.count("C"),s.count("CG")) for s in
                        (rows[i]["dna"] for i in indices)])
            pairs=match(x,kin)
            if not len(pairs):
                raise ValueError("No composition support")
            seed=SEED+10*SOURCES.index(sp)+ROLES.index(k)
            boot,n=weights(np.arange(len(pairs)),seed)
            selector=np.zeros((2*n,len(indices)))
            selector[np.arange(2*n),pairs.ravel()]=1
            w=np.vstack((w,selector))
            result[k]=(x,kin,pairs,boot,seed)
        elif kin.any():
            raise ValueError("Exposed external queries")
        selectors[k]=w,len(indices)
    return result,selectors


def balance(sp,k,design):
    x,kin,pairs,_,seed=design
    a,b=pairs.T
    out=dict(source=sp,role=k,seed=seed,queries=len(x),exposed=int(kin.sum()),pairs=len(a),
             exact=int((x[a]==x[b]).all(1).sum()),
             ordered_pair_sha=hashlib.sha256(pairs.astype("<i8").tobytes()).hexdigest())
    for i,name in enumerate(("gc","cpg")):
        out[name+"_before"]=x[kin,i].mean()-x[~kin,i].mean()
        out[name+"_after"]=(x[a,i]-x[b,i]).mean()
        out[name+"_mean_abs"]=np.abs(x[a,i]-x[b,i]).mean()
        out[name+"_max_abs"]=int(np.abs(x[a,i]-x[b,i]).max())
    return out


def pooled(values,boot):
    """One full estimate followed by the two members of each fixed pair, per predictor."""
    losses=np.column_stack(values)[1:].reshape(-1,2,len(values))
    if not np.array_equal(np.isnan(losses),np.broadcast_to(np.isnan(losses[:,:,:1]),losses.shape)):
        raise ValueError("Different query masks")
    keep=np.isfinite(losses).all((1,2))
    paired=losses[keep].reshape(keep.sum(),2*len(values))
    return estimate(boot,paired,keep).reshape(len(boot),2,len(values)),keep


def differences(loss):
    # Axes are draw, exposed/control, then BPNet-lite 7/25 and family, GC/CpG 7/25 and family.
    if loss.shape[1:]!=(2,4):
        raise ValueError("Expected two groups and four fits")
    gain=loss[:,:,1::2]-loss[:,:,::2]
    d=gain[:,0,:]-gain[:,1,:]
    return np.column_stack((d,d[:,0]-d[:,1]))


def report(meta,role,design,group):
    x,kin,pairs,boot,seed=design
    out=dict(meta,role=role,seed=seed,total=len(kin),exposed=int(kin.sum()),matched=len(pairs))
    order=[(arch,arm) for arch in ("bpnet_lite","gc_cpg") for arm in ARMS]
    means,keep=pooled([group[key][0][role][0] for key in order],boot)
    out["usable_pairs"]=int(keep.sum())
    a,b=pairs[keep].T
    for j,k in enumerate(("gc","cpg")):
        out[k+"_difference"]=np.mean(x[a,j]-x[b,j]) if len(a) else np.nan
    for i,(arch,arm) in enumerate(order):
        scores,checks,epoch=group[arch,arm]
        prefix=arch+("_hf_" if arm==ARMS[0] else "_family_")
        z=scores["zsv"][0][0]
        out[prefix+"zsv"]=z
        out[prefix+"full_gap"]=z-scores[role][0][0]
        out[prefix+"epoch"]=epoch
        for k in ("vt","pass_skill","selection_skill"):
            out[prefix+k]=checks[k]
        for j,k in enumerate(("kin","control")):
            out[prefix+k]=means[0,j,i]
            out[prefix+k+"_gap"]=z-means[0,j,i]
    for arch in ARCHS:
        out[arch+"_matched"]=int(matched(*(group[arch,arm][1] for arm in ARMS)))
    out["architectures_matched"]=int(all(matched(*(group[arch,arm][1] for arch in ARCHS)) for arm in ARMS))
    for k,v in zip(("bpnet_lite_D","gc_cpg_D","extra_D"),differences(means).T):
        append(out,k,v)
    return out


def run(root,mapping,reference,targets,base,out):
    if out.exists():
        raise FileExistsError(out)
    cohort=locked(root,mapping,reference)
    plans=plan(cohort,0)
    # Construct and freeze all matches before loading assay outcomes.
    designs={sp:design(cohort,plans,sp) for sp in SOURCES}
    matches=[balance(sp,r,designs[sp][0][r]) for sp in SOURCES for r in ROLES]
    outcomes,digest=panel(targets)
    outcomes=tuple(np.asarray(v,dtype=float) if i<2 else v for i,v in enumerate(outcomes))
    receipt,_=verified(base/"contrasts")
    if receipt["slot"]!=0 or receipt["targets"]!=digest or receipt["assignment_source"]!=cohort[-1]:
        raise ValueError("Wrong pilot")
    qc={(r["species"],r["assay"]+"_"+r["tissue"]):r["qc"] for r in roster()}
    grid={}
    for tag,q in plans:
        sp,arm=tag["source"],tag["method"]
        if arm not in ARMS:
            continue
        for arch in ARCHS:
            rec,meta=cell_data(base,tag,q,arch,outcomes[2],digest,cohort[-1])
            if meta["scores_sha256"]!=receipt["replays"]["_".join((sp,arm,arch))]:
                raise ValueError("Unlinked replay")
            for key,stats in collect(base,sp,tag,q,arch,rec,outcomes,designs[sp][1]):
                _,_,channel,e,s,mode=key
                record,checks,_=rec[channel,e,s,mode]
                group=grid.setdefault((sp,channel,e,s,mode),{})
                if (arch,arm) in group:
                    raise ValueError("Repeated outcome")
                group[arch,arm]=stats,checks,int(record["epoch"])
    if len(grid)!=128 or any(len(group)!=4 for group in grid.values()):
        raise ValueError("Incomplete outcome grid")
    rows=[]
    for (sp,c,e,s,mode),group in sorted(grid.items()):
        target,=[v for v in SOURCES if v!=sp]
        meta=dict(source=sp,target=target,channel=c,endpoint=e,stage=s,mode=mode,
                  source_qc=qc[sp,c],target_qc=qc[target,c])
        for k in ROLES:
            rows.append(report(meta,k,designs[sp][0][k],group))
    out.mkdir()
    table(out/"balance.tsv",matches)
    save(out,rows,source=receipt["scores_sha256"],graph=GROUPS,targets=digest,seed=SEED,draws=DRAWS,
         balance=sha(out/"balance.tsv"),gc_limit=6,cpg_limit=1,
         note="Exploratory composition-matched query pairs. Fixed predictors. No causal interpretation.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","targets","base","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
