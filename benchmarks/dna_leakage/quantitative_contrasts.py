"""Join verified quantitative replays on the locked allocation, without pooling tissues."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from external_fit import ROLES
from intervention import verified
from profile_panel import CHANNELS, roster, sha
from quantitative_fit import ARCHS, BATCH, BP, EPOCHS
from quantitative_grid import ARMS, COHORT, EXTERNAL, GROUPS, SOURCES, locked, panel, plan
from quantitative_metrics import STRATA, EVALUATION, matched
from quantitative_replay import ENDPOINTS, order_digest, replay_tag
from quantitative_stopping import histories, shared_rows
from zsv import save

STAGES=("selected","last")
BASE="hf_w7_t25"
METRICS=("val","test","zsv","gap","absolute_gap","test_gap","absolute_test_gap")


def counts(ends,q,channel,endpoint):
    """Independent denominator checks, counting repeated sampled observations."""
    col=CHANNELS.index(channel)
    result={}
    for role,ix in q.items():
        v=ends[ix,col]
        if endpoint=="level":
            result[role+"_n"]=len(v)
        else:
            result[role+"_n"]=int((v>0).sum())
            result[role+"_empty_fraction"]=float((v==0).mean())
            for s,mask in zip(STRATA,((v>0)&(v<10),(v>=10)&(v<20),v>=20)):
                result[role+"_"+s+"_n"]=int(mask.sum())
    return result


def same(x,y):
    if not np.isclose(float(x),float(y),rtol=0,atol=1e-10,equal_nan=True):
        raise ValueError("Inconsistent quantitative metric or denominator")


def losses(row,stratum):
    suffix="" if stratum=="all" else "_"+stratum
    values={k:float(row[k+suffix]) if row["available"]=="1" else np.nan for k in EVALUATION}
    for role,key in (("val","gap"),("test","test_gap")):
        values[key]=values["zsv"]-values[role]
        values["absolute_"+key]=abs(values[key])
    return values


def validate(row,denom):
    level=row["endpoint"]=="level"
    exists=level or row["stage"]=="last" or denom["source_val_n"]>0
    if row["available"]!=str(int(exists)):
        raise ValueError("Unexpected checkpoint availability")
    if not exists:
        if row["pass_skill"]!="0" or row["epoch"] or any(row[k] for k in METRICS):
            raise ValueError("A missing selection cannot supply scores")
        return dict(pass_skill=0,vt=0,selection_skill=np.nan)
    epoch=int(row["epoch"])
    if not 1<=epoch<=EPOCHS or (row["stage"]=="last" and epoch!=EPOCHS):
        raise ValueError("Invalid checkpoint")
    for k,n in denom.items():
        same(row[k],n)
    gates={}
    for role in ROLES:
        loss=float(row[role])
        for s in (("",) if level else ("",*("_"+name for name in STRATA))):
            value=float(row[role+s])
            if (denom[role+s+"_n"]>0 and (not np.isfinite(value) or value<0)
                    or denom[role+s+"_n"]==0 and not np.isnan(value)):
                raise ValueError("Loss does not match the coverage mask")
        ok=loss<float(row[role+"_null"])
        if role in EVALUATION:
            ok &= (float(row[role+"_rho"])>0 if level else loss<float(row[role+"_uniform"]))
        gates[role]=ok
        same(row[role+"_pass"],int(ok))
    for k,v in losses(row,"all").items():
        same(row[k],v)
    same(row["pass_skill"],int(all(gates.values())))
    base=float(row["source_val_null"])
    skill=1-float(row["source_val"])/base if base>0 else np.nan
    same(row["selection_skill"],skill)
    return dict(pass_skill=int(all(gates.values())),vt=int(gates["val"] and gates["test"]),
                selection_skill=skill)


def cell_index(rows,tag,q,arch,ends):
    required=replay_tag(tag,q["train"])
    expected={(c,e,s,m) for c,e,s in product(CHANNELS,ENDPOINTS,STAGES)
              for m in (c.split("_")[0],"shared")}
    result={}
    for row in rows:
        key=tuple(row[k] for k in ("channel","endpoint","stage","mode"))
        if key not in expected or key in result:
            raise ValueError("Unexpected or repeated readout")
        if row["arch"]!=arch or any(row[k]!=str(v) for k,v in required.items()):
            raise ValueError("Changed architecture or allocation")
        denom=counts(ends,q,*key[:2])
        result[key]=(row,validate(row,denom),denom)
    if set(result)!=expected:
        raise ValueError("Incomplete checkpoint panel")
    for (c,e,s,m),(r,_,_) in result.items():
        if s=="selected" and r["epoch"]==str(EPOCHS):
            last=result[c,e,"last",m][0]
            if any(r[k]!=last[k] for k in r if k!="stage"):
                raise ValueError("Two scores for a single checkpoint")
    return result


def cell_data(base,tag,q,arch,ends,digest,reference):
    name="_".join((tag["source"],tag["method"],arch))
    train,_=verified(base/"cells"/name)
    replay,rows=verified(base/"replays"/name)
    spec=dict(arch=arch,preflight=False,graph=GROUPS,cohort=COHORT,external=EXTERNAL,
              targets=digest,assignment_source=reference,epochs=EPOCHS,batch=BATCH,
              bpnet=BP if arch=="bpnet_lite" else None,optimizer="AdamW 0.001, wd=0.01",
              order_sha=order_digest(tag["seed"],len(q["train"]),EPOCHS))
    if (replay["fit_scores"]!=train["scores_sha256"] or replay["fit_commit"]!=train["commit"]
            or train["torch"]!=replay["torch"]
            or any(t[k]!=v for t in (train,replay) for k,v in spec.items())):
        raise ValueError("Unpaired replay or training configuration")
    return cell_index(rows,tag,q,arch,ends),replay


def effect(records):
    """Two rows give A minus B. Four give (A minus B) single minus joint."""
    if len(records) not in (2,4):
        raise ValueError("Expected a pair or two paired differences")
    for k in EVALUATION:
        if len({r[k+"_n"] for r in records})!=1:
            raise ValueError("Different query denominators")
    pairs=((0,1),) if len(records)==2 else ((0,2),(1,3))
    finite=all(np.isfinite(r["selection_skill"]) for r in records)
    delta=max(abs(records[i]["selection_skill"]-records[j]["selection_skill"])
              for i,j in pairs) if finite else np.nan
    out=dict(available=int(all(r["available"] for r in records)),
             full_output_vt=int(all(r["vt"] for r in records)),
             full_output_pass=int(all(r["pass_skill"] for r in records)),
             max_source_difference=delta,
             full_output_matched=int(all(matched(records[i],records[j]) for i,j in pairs)),
             **{k+"_n":records[0][k+"_n"] for k in EVALUATION})
    for k in METRICS:
        values=[r[k] for r in records]
        out["delta_"+k]=values[0]-values[1]-(values[2]-values[3] if len(values)==4 else 0)
    z,g=out["delta_zsv"],out["delta_absolute_gap"]
    out["estimable"]=int(np.isfinite([z,g]).all())
    out["both"]=int(z>0 and g>0) if out["estimable"] else None
    return out


def comparisons(arms,assay):
    filters=[(a,"family") for a in (BASE,"hf_w7_t60","naive")]
    if "family_gc" in arms:
        filters.extend([(BASE,"family_gc"),("family","family_gc")])
    filters=[(a,b) for a,b in filters if a in arms and b in arms]
    modes=(assay,"shared")
    for arch in ARCHS:
        for a,b in filters:
            group=[(arch,m,arm) for m in modes for arm in (a,b)]
            for j,m in enumerate(modes):
                yield "filter",arch,m,"",a,b,group[j*2:j*2+2]
            yield "interaction",arch,"single_minus_joint","",a,b,group
        for arm in arms:
            yield "sharing",arch,"",arm,assay,"shared",[(arch,m,arm) for m in modes]
    for arm,m in product(arms,modes):
        yield "composition","",m,arm,"gc_cpg","bpnet_lite",[(a,m,arm) for a in ("gc_cpg","bpnet_lite")]


def role_data(index,arch,mode,arm,key,s):
    row,checks,denom=index[arch,arm][(*key,mode)]
    suffix="" if s=="all" else "_"+s
    available=int(row["available"])
    obs=dict(arch=arch,mode=mode,method=arm,epoch=row["epoch"],available=available,
             assignment=row["assignment"],val_kin=row["val_kin"],test_kin=row["test_kin"],
             assigned_train_n=row["assigned_train_n"],unique_train=row["unique_train"],
             **checks,**losses(row,s))
    for role in ROLES:
        obs[role+"_n"]=denom[role+suffix+"_n"]
        obs[role+"_empty_fraction"]=denom.get(role+"_empty_fraction",np.nan)
        for extra in ("","_null","_rho","_uniform"):
            raw=row[role+suffix+extra] if role+suffix+extra in row else ""
            obs[role+extra]=float(raw) if raw else np.nan
    return obs


def run(root,mapping,reference,targets,base,slot,out,common_epoch=False):
    if out.exists():
        raise FileExistsError(out)
    cohort=locked(root,mapping,reference)
    plans=plan(cohort,slot)
    (_,_,ends),digest=panel(targets)
    qc={(r["species"],r["assay"]+"_"+r["tissue"]):r["qc"] for r in roster()}
    arms=(*ARMS,"family_gc") if slot<20 else ARMS
    extra={}
    if common_epoch:
        folder=base/"contrasts"
        receipt,_=verified(folder)
        if (receipt["observed"]!=sha(folder/"observed.tsv") or receipt["slot"]!=slot
                or receipt["targets"]!=digest or receipt["assignment_source"]!=cohort[-1]):
            raise ValueError("Incompatible primary contrasts")
        arms=(BASE,"family")
        extra=dict(primary=receipt["scores_sha256"],stopping="Common source minimum within architecture and output")
    observed,results,inputs,versions=[],[],{},set()
    for sp in SOURCES:
        target,=[s for s in SOURCES if s!=sp]
        index,curves={},{}
        common=None
        for tag,q in plans:
            if tag["source"]!=sp or tag["method"] not in arms:
                continue
            if common is None:
                common=q
            for role in ROLES:
                if role!="train":
                    np.testing.assert_array_equal(q[role],common[role])
            for arch in ARCHS:
                name="_".join((sp,tag["method"],arch))
                rows,m=cell_data(base,tag,q,arch,ends,digest,cohort[-1])
                index[arch,tag["method"]]=rows
                versions.add(m["torch"])
                inputs[name]=m["scores_sha256"]
                if common_epoch:
                    if receipt["replays"][name]!=inputs[name]:
                        raise ValueError("Changed primary replay")
                    curves[arch,tag["method"]]=histories(base/"cells"/name,rows,m)
        if set(index)!=set(product(ARCHS,arms)) or len(versions)!=1:
            raise ValueError("Incomplete or heterogeneous model grid")
        if common_epoch:
            for arch in ARCHS:
                for cell,key,row,denom in shared_rows(index,curves,arch,arms):
                    index[cell][key]=(row,validate(row,denom),denom)
        for key in product(CHANNELS,ENDPOINTS,("common",) if common_epoch else STAGES):
            channel,endpoint,stage=key
            assay,tissue=channel.split("_")
            for s in (("all",) if endpoint=="level" else ("all",*STRATA)):
                label=dict(slot=slot,source=sp,target=target,assay=assay,tissue=tissue,
                           source_qc=qc[sp,channel],target_qc=qc[target,channel],
                           endpoint=endpoint,stage=stage,stratum=s)
                grid={k:role_data(index,*k,key,s) for k in product(ARCHS,(assay,"shared"),arms)}
                observed.extend(dict(label,**row) for row in grid.values())
                for axis,arch,mode,arm,a,b,order in comparisons(arms,assay):
                    if common_epoch and axis=="composition":
                        continue
                    results.append(dict(label,axis=axis,arch=arch,mode=mode,method=arm,
                                        first=a,second=b,**effect([grid[k] for k in order])))
    out.mkdir()
    with (out/"observed.tsv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=observed[0],delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(observed)
    save(out,results,slot=slot,replays=inputs,observed=sha(out/"observed.tsv"),targets=digest,
         assignment_source=cohort[-1],torch=versions.pop(),graph=GROUPS,**extra,
         note="First minus second. Interaction is single minus joint filter effect. Gates use full outputs.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","targets","base","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--slot",type=int,required=True)
    p.add_argument("--common-epoch",action="store_true")
    run(**vars(p.parse_args()))
