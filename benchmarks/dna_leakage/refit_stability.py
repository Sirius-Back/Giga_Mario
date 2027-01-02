"""Descriptive stability of family vs hashFrag 7/25 over every paired S68 refit."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from intervention import verified
from nt_transfer import table
from nt_transfer_audit import ASSAYS, TISSUES, check_metrics, pair
from profile_panel import roster, sha
from quantitative_contrasts import ARCHS, BASE, EVALUATION, METRICS, STRATA, effect
from refit_ledger import GROUPS, SLOTS, SOURCES, complete, linked, require, verify_series
from zsv import save

ARMS=(BASE,"family")
KEY=("source","assay","tissue","arch","endpoint","stratum")
NT={"0":"nt_frozen","1":"nt_tuned"}
LABEL=(*KEY,"target","source_qc","target_qc","mode")
RULES=("selected","last","common")
DELTAS=("delta_zsv","delta_absolute_gap","delta_absolute_test_gap")


def key(r):
    return tuple(r[k] for k in KEY)+ (r["stage"],)


def panel_keys():
    for sp,a in product(SOURCES,ASSAYS):
        for tissue,arch in product((*TISSUES,"macro"),NT.values()):
            for stage in RULES if tissue=="macro" else RULES[:2]:
                yield sp,a,tissue,arch,"binary","all",stage
        for tissue,arch,stage in product(TISSUES,ARCHS,RULES):
            yield sp,a,tissue,arch,"level","all",stage
            for s in ("all",*STRATA):
                yield sp,a,tissue,arch,"shape",s,stage


def relative_skill(x,k):
    baseline=float(x[k+"_null"])
    if x["endpoint"]=="shape":
        baseline=min(baseline,float(x[k+"_uniform"]))
    return 1-float(x[k])/baseline if baseline>0 else np.nan


def read_slot(nt,quantitative,tags,qc):
    """Check links in the complete ledger and rebuild only its shared filter contrasts."""
    ref=next(iter(tags.values()))
    obs,checks=[],{}
    sizes={}
    for name,n,total in (("contrasts",2560,5440),("common",640,800)):
        folder=quantitative/name
        m,scores=verified(folder)
        require(m["scores_sha256"]==ref[name] and len(scores)==total and m["slot"]==ref["slot"]
                and (name!="common" or m["primary"]==ref["contrasts"]),"Unlinked quantitative contrasts")
        for r in linked(folder/"observed.tsv",m["observed"],n):
            if r["method"] in ARMS:
                obs.append(r)
                if r["endpoint"]=="level":
                    counts={k+"_n":int(r[k+"_n"]) for k in EVALUATION}
                    require(sizes.setdefault(r["source"],counts)==counts,"Changed full query set")
        for r in scores:
            if (r["first"],r["second"])==ARMS and r["axis"] in ("filter","interaction"):
                checks[key(r),r["mode"]]=r
    for name,digest,total in (("audit","nt",80),("common","nt_common",8)):
        folder=nt/name
        m,scores=verified(folder)
        require(m["scores_sha256"]==ref[digest] and len(scores)==total and m["slot"]==ref["slot"]
                and (name!="common" or m["source"]==ref["nt"]),"Unlinked NT contrasts")
        if name=="audit":
            rows=linked(folder/"macro.tsv",m["files"]["macro.tsv"],64)
            rows+=linked(folder/"tissues.tsv",m["files"]["tissues.tsv"],256)
        else:
            rows=linked(folder/"macro.tsv",m["macro"],32)
        for r in rows+scores:
            require(r["origin"]=="pretrained","Unexpected origin")
            r.update(arch=NT[r["tune"]],endpoint="binary",stratum="all")
        for r in rows:
            r.update(available=1,selection_skill=1-float(r["source_val"])/float(r["source_val_null"]),
                     **sizes[r["source"]])
        obs.extend(rows)
        for r in scores:
            checks[key(r),"nt"]=r
    require(len(checks)==1528,"Incomplete paired contrasts")
    groups=defaultdict(dict)
    for r in obs:
        sp,a,t=r["source"],r["assay"],r["tissue"]
        target,=[v for v in SOURCES if v!=sp]
        tag=tags[sp,r["method"]]
        require(int(r["slot"])==ref["slot"] and int(r.get("seed",tag["seed"]))==int(tag["seed"])
                and float(tag["zsv_kin"])==0,"Mixed slots or target kin")
        if r["endpoint"]!="binary" or r["stage"]!="common":
            require(r["assignment"]==tag["assignment"],"Unpaired assignment")
        for k,v in (("target",target),("source_qc",sp),("target_qc",target)):
            label=v if k=="target" else ("mixed" if t=="macro" else qc[v,a,t])
            require(r.setdefault(k,label)==label,"Inconsistent direction or QC")
        for field in ("vt","pass_skill","available",*(k+"_n" for k in EVALUATION)):
            r[field]=int(r[field])
        for field in (*EVALUATION,"selection_skill","gap"):
            r[field]=float(r[field])
        r.update(absolute_gap=abs(r["gap"]),test_gap=r["zsv"]-r["test"],
                 absolute_test_gap=abs(r["zsv"]-r["test"]))
        require(np.isclose(r["gap"],r["zsv"]-r["val"],atol=1e-10,rtol=0,equal_nan=True),
                "Inconsistent signed gap")
        group=groups[key(r)]
        item=r["mode"],r["method"]
        require(item not in group,"Repeated observation")
        group[item]=r
    require(set(groups)==set(panel_keys()) and len(obs)==2272,"Incomplete output grid")
    for label,group in sorted(groups.items()):
        four=[group[m,arm] for m in (label[1],"shared") for arm in ARMS]
        yield from paired(four,tags,checks)


def paired(four,tags,checks):
    r=four[0]
    label=key(r)
    if r["stage"] in ("common","last"):
        require(len({x["epoch"] for x in four})==1,"Unequal common epochs")
    interaction=effect(four)
    pairs=[effect(four[:2]),effect(four[2:])]
    if r["endpoint"]=="binary":
        receipt=checks[label,"nt"]
        check_metrics(receipt,pair(*four))
        require(int(receipt["usable"])==interaction["full_output_matched"],"Changed NT learning gate")
    else:
        for mode,d in zip((r["assay"],"shared","single_minus_joint"),[*pairs,interaction]):
            receipt=checks[label,mode]
            check_metrics(receipt,{k:v for k,v in d.items() if v is not None})
            require(d["both"] is not None or not receipt["both"],"Undefined effect counted as a loss")
    for i,d in enumerate(pairs):
        current=four[2*i]
        out={k:current[k] for k in LABEL}
        out.update(slot=int(r["slot"]),stage=r["stage"],**d,
                   four_matched=interaction["full_output_matched"],
                   all_matched=int(interaction["full_output_matched"] and
                                   all(p["full_output_matched"] for p in pairs)))
        for k in (*DELTAS,"delta_gap","delta_test_gap"):
            out["interaction_"+k]=interaction[k]
            out["magnitude_"+k]=abs(pairs[0][k])-abs(pairs[1][k])
        for arm,x in zip(("hf","family"),four[2*i:2*i+2]):
            tag=tags[x["source"],x["method"]]
            for k in ("assignment","unique_train","val_kin","test_kin","zsv_kin"):
                out[arm+"_"+k]=tag[k]
            for k in EVALUATION:
                out[arm+"_"+k+"_skill"]=relative_skill(x,k)
                for suffix in ("_auc","_rho"):
                    out[arm+"_"+k+suffix]=float(x.get(k+suffix,np.nan))
            for k in (*METRICS,"epoch","vt","pass_skill","selection_skill"):
                out[arm+"_"+k]=x[k]
        yield out


def stats(rows):
    """Gates describe sensitivity. All draws, including failed fits, stay in the table."""
    good=[r for r in rows if r["estimable"]]
    wins=[r for r in good if r["both"]]
    out=dict(n=len(rows),estimable=len(good),both=len(wins),
             both_and_test=sum(r[DELTAS[2]]>0 for r in wins))
    for k in ("full_output_vt","full_output_pass","full_output_matched","four_matched","all_matched"):
        out[k]=sum(r[k] for r in rows)
        out[k+"_estimable"]=sum(r[k] for r in good)
        out[k+"_both"]=sum(r[k] for r in wins)
    for k in ("hf_vt","family_vt","hf_pass_skill","family_pass_skill"):
        out[k]=sum(r[k] for r in rows)
    for arm,k in product(("hf","family"),EVALUATION):
        field=arm+"_"+k+"_skill"
        values=[r[field] for r in rows if np.isfinite(r[field])]
        out[field+"_median"]=np.median(values) if values else np.nan
        out[field+"_n"]=len(values)
    for k in (*DELTAS,"hf_gap","family_gap","hf_test_gap","family_test_gap","hf_zsv","family_zsv",
              *("magnitude_"+d for d in (*DELTAS,"delta_gap","delta_test_gap")),*("interaction_"+d for d in (*DELTAS,"delta_gap","delta_test_gap"))):
        x=np.asarray([r[k] for r in rows if np.isfinite(r[k])])
        out[k+"_median"]=np.median(x) if len(x) else np.nan
        out[k+"_positive"]=int((x>0).sum())
        out[k+"_negative"]=int((x<0).sum())
        out[k+"_ties"]=int((x==0).sum())
    return out


def stopping(index,rules):
    """Track joint persistence and sign flips within the same allocation and seed."""
    complete(list(index.values()),("slot","stage"),product(SLOTS,rules))
    grid=[[index[i,s] for s in rules] for i in SLOTS]
    good=[g for g in grid if all(r["estimable"] for r in g)]
    wins=[g for g in good if all(r["both"] for r in g)]
    out=dict(rules=",".join(rules),n=len(grid),complete=len(good),both_all=len(wins),
             both_all_pair_matched=sum(all(r["full_output_matched"] for r in g) for g in wins),
             both_all_fully_matched=sum(all(r["all_matched"] for r in g) for g in wins),
             both_all_test=sum(all(r[DELTAS[2]]>0 for r in g) for g in wins))
    for k in DELTAS:
        out[k+"_flip"]=sum(min(r[k] for r in g)<0<max(r[k] for r in g) for g in good)
    return out


def summarize(draws):
    groups=defaultdict(dict)
    for r in draws:
        index=groups[tuple(r[k] for k in LABEL)]
        item=r["slot"],r["stage"]
        require(item not in index,"Repeated refit")
        index[item]=r
    scores,stops=[],[]
    for label,index in sorted(groups.items()):
        meta=dict(zip(LABEL,label))
        rules=RULES[:2] if meta["endpoint"]=="binary" and meta["tissue"]!="macro" else RULES
        stops.append(dict(meta,**stopping(index,rules)))
        for s in rules:
            scores.append(dict(meta,stage=s,**stats([index[i,s] for i in SLOTS])))
    require(len(scores)==1136 and len(stops)==400,"Incomplete stability tables")
    return scores,stops


def run(ledger,nt,quantitative,out):
    if out.exists():
        raise FileExistsError(out)
    meta,records=verified(ledger)
    require(meta["graph"]==GROUPS,"Changed component graph")
    for r in records:
        r["slot"]=int(r["slot"])
        require(int(r["shared_assignment"])==int(r["method"] in ARMS),"Changed shared filters")
    verify_series(records)
    qc={(r["species"],r["assay"],r["tissue"]):r["qc"] for r in roster()}
    draws=[]
    for i in SLOTS:
        tags={(r["source"],r["method"]):r for r in records if r["slot"]==i}
        name=f"slot_{i}"
        draws.extend(read_slot(nt/name,quantitative/name,tags,qc))
    scores,stops=summarize(draws)
    out.mkdir()
    table(out/"draws.tsv",draws)
    table(out/"stopping.tsv",stops)
    save(out,scores,ledger=meta["scores_sha256"],graph=GROUPS,draws=sha(out/"draws.tsv"),
         stopping=sha(out/"stopping.tsv"),slots=list(SLOTS),
         note="7/25 minus family. Queries paired within draws and resampled between draws. No tail intervals.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("ledger","nt","quantitative","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
