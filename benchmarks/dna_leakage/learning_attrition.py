"""Reconstruct attrition by role and comparison axis for the frozen S68 refits."""
import argparse
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path

from intervention import verified
from nt_transfer import table
from profile_panel import sha
from refit_ledger import SLOTS, linked, require
from refit_stability import ARMS, NT, RULES, panel_keys
from role_resampling import LEDGER, ROLES
from zsv import save

DRAWS="f34531c7e4ffe97bbc8925c019f23e833f52421b1e415c8829a630b48845fc97"
KEY=("source","assay","tissue","arch","endpoint")
EVAL=("val","test","zsv")


def assess(row):
    """Use the original output-specific baseline and auxiliary checks."""
    endpoint=row["endpoint"]
    require(endpoint in ("level","shape","binary"),"Unknown endpoint")
    require(int(row.get("available",1))==1,"Missing full output")
    flags={}
    for role in ROLES:
        y=float(row[role])
        null=float(row[role+"_null"])
        require(isfinite(y) and isfinite(null) and null>0,"Invalid loss or baseline")
        passed=y<null
        if role in EVAL:
            if endpoint=="level":
                passed &= float(row[role+"_rho"])>0
            elif endpoint=="shape":
                passed &= y<float(row[role+"_uniform"])
            else:
                passed &= float(row[role+"_auc"])>.5
        flags[role]=int(passed)
    require(int(row["vt"])==flags["val"]*flags["test"] and
            int(row["pass_skill"])==all(flags.values()),"Incorrect learning flags")
    skill=1-float(row["source_val"])/float(row["source_val_null"])
    require(isclose(skill,float(row.get("selection_skill",skill)),abs_tol=1e-12),"Wrong source skill")
    return dict(flags,skill=skill)


def pair_flags(a,b):
    f={k:int(a[k] and b[k]) for k in ROLES}
    delta=abs(a["skill"]-b["skill"])
    return dict(f,balanced=int(delta<=.05),difference=delta)


def cascade(rows):
    """Across stops require each check at every applicable stop, without averaging."""
    flags={k:int(all(x[k] for x in rows)) for k in (*ROLES,"balanced")}
    vt=flags["val"]*flags["test"]
    source=vt*flags["train"]*flags["source_val"]
    full=source*flags["zsv"]
    matched=full*flags["balanced"]
    return dict(flags,vt=vt,source_ok=source,full=full,matched=matched,
                fail_val_only=(1-flags["val"])*flags["test"],
                fail_test_only=(1-flags["test"])*flags["val"],
                fail_both=(1-flags["test"])*(1-flags["val"]),
                fail_source=vt-source,fail_external=source-full,fail_balance=full-matched)


def observations(nt,quantitative,ref):
    for name,total in (("contrasts",2560),("common",640)):
        folder=quantitative/name
        m,_=verified(folder)
        require(m["scores_sha256"]==ref[name],"Wrong quantitative table")
        for r in linked(folder/"observed.tsv",m["observed"],total):
            if r["method"] in ARMS and r["stratum"]=="all":
                yield r
    for name,digest in (("audit","nt"),("common","nt_common")):
        folder=nt/name
        m,_=verified(folder)
        require(m["scores_sha256"]==ref[digest],"Wrong NT table")
        if name=="audit":
            rows=linked(folder/"macro.tsv",m["files"]["macro.tsv"],64)
            rows+=linked(folder/"tissues.tsv",m["files"]["tissues.tsv"],256)
        else:
            rows=linked(folder/"macro.tsv",m["macro"],32)
        for r in rows:
            require(r["origin"]=="pretrained","Unexpected origin")
            yield dict(r,arch=NT[r["tune"]],endpoint="binary")


def index_draws(rows):
    groups=defaultdict(list)
    for r in rows:
        key=tuple(r[k] for k in (*KEY,"slot","stage","mode"))
        groups[key].append(r)
    result={}
    for key,g in groups.items():
        full,=[x for x in g if x["stratum"]=="all"]
        for field in ("full_output_vt","full_output_pass","full_output_matched","four_matched","all_matched"):
            require(all(x[field]==full[field] for x in g),"Stratum changed full learning check")
        result[key]=full
    return result


def compare(label,group,draws):
    assay=label[1]
    modes=(assay,"shared")
    pairs={}
    for mode in modes:
        d=draws[(*label,mode)]
        a,b=[group[mode,p] for p in ARMS]
        f=pair_flags(a,b)
        pairs["filter",mode]=f
        check=cascade([f])
        for k,name in (("vt","vt"),("full","pass"),("matched","matched")):
            require(check[k]==int(d["full_output_"+name]),"Filter gate mismatch")
        for x,prefix in ((a,"hf"),(b,"family")):
            require(isclose(x["skill"],float(d[prefix+"_selection_skill"]),abs_tol=1e-12)
                    and all(x[k] for k in ROLES)==int(d[prefix+"_pass_skill"])
                    and x["val"]*x["test"]==int(d[prefix+"_vt"]),"Arm mismatch")
    for p in ARMS:
        pairs["mode",p]=pair_flags(group[assay,p],group["shared",p])
    for mode in modes:
        d=draws[(*label,mode)]
        require(all(cascade([pairs["mode",p]])["matched"] for p in ARMS)==int(d["four_matched"])
                and all(cascade([x])["matched"] for x in pairs.values())==int(d["all_matched"]),
                "Interaction mismatch")
    return pairs


def summarize(records):
    groups=defaultdict(dict)
    for r in records:
        label=tuple(r[k] for k in (*KEY,"axis","condition"))
        key=r["slot"],r["stage"]
        require(key not in groups[label],"Repeated pair")
        groups[label][key]=r
    scores=[]
    for label,idx in sorted(groups.items()):
        stops=RULES[:2] if label[4]=="binary" and label[2]!="macro" else RULES
        require(set(idx)=={(s,k) for s in SLOTS for k in stops},"Missing slot or stage")
        for stage in (*stops,"all"):
            rules=stops if stage=="all" else (stage,)
            flags=[cascade([idx[i,k] for k in rules]) for i in SLOTS]
            scores.append(dict(zip((*KEY,"axis","condition"),label),stage=stage,
                               rules=len(rules),n=len(flags),
                               **{k:sum(x[k] for x in flags) for k in flags[0]}))
    return scores


def run(ledger,summary,nt,quantitative,out):
    if out.exists():
        raise FileExistsError(out)
    tags=linked(ledger/"scores.tsv",LEDGER,160)
    draws=index_draws(linked(summary/"draws.tsv",DRAWS,22720))
    require(len(draws)==11200,"Incomplete full outputs")
    records=[]
    arms=[]
    for i in SLOTS:
        name=f"slot_{i}"
        ref=next(r for r in tags if int(r["slot"])==i)
        groups=defaultdict(dict)
        for r in observations(nt/name,quantitative/name,ref):
            label=tuple(r[k] for k in (*KEY,"slot","stage"))
            item=r["mode"],r["method"]
            require(int(r["slot"])==i and item not in groups[label],"Crossed slot or duplicate")
            d=draws[(*label,r["mode"])]
            prefix="hf" if item[1]==ARMS[0] else "family"
            require(int(r["epoch"])==int(d[prefix+"_epoch"]) and
                    r.get("assignment",d[prefix+"_assignment"])==d[prefix+"_assignment"],
                    "Changed epoch or assignment")
            a=assess(r)
            groups[label][item]=a
            arms.append(dict({k:r[k] for k in (*KEY,"slot","stage","mode","method","epoch")},
                             **a,source_loss=r["source_val"],source_null=r["source_val_null"]))
        expected={(*k[:5],str(i),k[-1]) for k in panel_keys() if k[5]=="all"}
        require(set(groups)==expected,"Incomplete full output grid")
        for label,g in sorted(groups.items()):
            require(len(g)==4,"Incomplete quartet")
            for (axis,cond),values in compare(label,g,draws).items():
                records.append(dict(zip(KEY,label),slot=i,stage=label[-1],
                                    axis=axis,condition=cond,**values))
    scores=summarize(records)
    require(len(arms)==len(records)==22400,"Incomplete audit")
    out.mkdir()
    table(out/"arms.tsv",arms)
    table(out/"pairs.tsv",records)
    save(out,scores,ledger=LEDGER,draws=DRAWS,arms=sha(out/"arms.tsv"),pairs=sha(out/"pairs.tsv"),
         note="Descriptive gates on all refits. Source skill matched at 0.05. No selection by ZSV.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("ledger","summary","nt","quantitative","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
