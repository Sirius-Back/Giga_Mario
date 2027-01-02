"""Audit one completed paired NT transfer pilot, including each held-out tissue."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from external_fit import report, ROLES
from external_heads import compare
from intervention import verified
from nt_transfer import BATCH, EPOCHS, FILTERS, INITIAL, NT, allocation, epoch_order, table
from quantitative_fit import membership
from quantitative_grid import locked, plan
from reciprocal_outputs import per_output
from tissue_data import ASSAYS, TISSUES
from tissue_fit import MODES, select
from tissue_rebuild import GROUPS, SOURCES
from zsv import save

STAGES=("selected","last")
ARTIFACTS=("history.tsv","predictions.npz","tissues.tsv","states.pt")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def replay_epochs(trace,assays,epochs=EPOCHS):
    index={(r["assay"],int(r["epoch"])):r for r in trace}
    expected={(a,e) for a in assays for e in range(1,epochs+1)}
    if len(trace)!=len(expected) or set(index)!=expected:
        raise ValueError("Incomplete or duplicated epoch history")
    result={}
    for a in assays:
        loss=[float(index[a,e]["source_val"]) for e in range(1,epochs+1)]
        if not np.isfinite(loss).all():
            raise ValueError("Invalid source selection loss")
        result[a,"selected"]=index[a,int(np.argmin(loss))+1]
        result[a,"last"]=index[a,epochs]
    return result


def check_metrics(stored,expected):
    for k,value in expected.items():
        if isinstance(value,str):
            if stored[k]!=value:
                raise ValueError("Mismatch in "+k)
        elif not np.isclose(float(stored[k]),value,rtol=0,atol=1e-10,equal_nan=True):
            raise ValueError("Metric mismatch in "+k)


def pair(solo_hf,solo_family,joint_hf,joint_family):
    rows=(solo_hf,solo_family,joint_hf,joint_family)
    def complete(r):
        return dict(r,test_gap=float(r["zsv"])-float(r["test"]))
    d=compare(*(complete(r) for r in rows))
    d["all_val_test"]=int(all(int(r["vt"]) for r in rows))
    for label,a,b in (("solo",solo_hf,solo_family),("joint",joint_hf,joint_family)):
        d[label+"_zsv"]=float(a["zsv"])-float(b["zsv"])
        d[label+"_abs_gap"]=abs(float(a["gap"]))-abs(float(b["gap"]))
    d["interaction_abs_gap"]=d["solo_abs_gap"]-d["joint_abs_gap"]
    return d


def audit_fit(path,tag,mode,q,y,expected):
    m,scores=verified(path)
    if any(m[k]!=v for k,v in expected.items()):
        raise ValueError("Unpaired fit metadata")
    if (m["final_encoder"]!=m["start_encoder"])!=bool(tag["tune"]):
        raise ValueError("Wrong encoder update status")
    for name in ARTIFACTS:
        with (path/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=m["files"][name]:
                raise ValueError("Damaged fit artifact "+name)
    assays=[a for a in ASSAYS if mode in (a,"shared")]
    history=replay_epochs(read(path/"history.tsv"),assays)
    index={(r["assay"],r["stage"]):r for r in scores}
    if set(index)!=set(history) or len(index)!=len(scores):
        raise ValueError("Incomplete fit scores")
    tissues=read(path/"tissues.tsv")
    by_tissue={(r["assay"],r["stage"],r["tissue"]):r for r in tissues}
    if len(by_tissue)!=len(tissues) or len(tissues)!=len(scores)*len(TISSUES):
        raise ValueError("Incomplete tissue scores")
    ids,local=membership(q,len(y))
    records=[]
    with np.load(path/"predictions.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(ids,f["ids"])
        for role in ROLES:
            np.testing.assert_array_equal(local[role],f[role])
        for (assay,stage),h in history.items():
            r=index[assay,stage]
            check_metrics(r,dict(tag,mode=mode,epoch=int(h["epoch"])))
            obs=y[ids][:,select(assay)]
            pred=f[assay+"_"+stage]
            stats=report(obs,pred,obs[local["train"]].mean(0),local)
            check_metrics(h,stats)
            check_metrics(r,stats)
            vt=int(all(stats[k]<stats[k+"_null"] and stats[k+"_auc"]>.5 for k in ("val","test")))
            base=dict(tag,mode=mode,assay=assay,stage=stage,epoch=int(r["epoch"]))
            records.append(dict(base,tissue="macro",vt=vt,**stats))
            for t in per_output(r,obs,pred,local):
                stored=by_tissue[assay,stage,t["tissue"]]
                check_metrics(stored,dict(t,stage=stage,origin=tag["origin"],tune=tag["tune"]))
                records.append({**t,**base})
    return m,scores,records


def contrasts(records):
    index={(r["source"],r["origin"],r["tune"],r["assay"],r["stage"],r["tissue"],r["mode"],r["method"]):r
           for r in records}
    if len(index)!=len(records):
        raise ValueError("Repeated readout")
    result=[]
    for key in sorted({k[:6] for k in index}):
        sp,origin,tune,a,stage,tissue=key
        four=[index[key+(mode,arm)] for mode in (a,"shared") for arm in ("hf_w7_t25","family")]
        result.append(dict(source=sp,origin=origin,tune=tune,assay=a,stage=stage,tissue=tissue,**pair(*four)))
    if 4*len(result)!=len(index):
        raise ValueError("Unmatched predictions")
    return result


def run(root,mapping,baseline,pilot,out,slot=0,*,encoder_spec=NT):
    cohort=locked(root,mapping,baseline/"heads_nt_random")
    y=np.asarray([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in cohort[0]],float)
    origins,seed=allocation(slot)
    plans=plan(cohort,slot)
    meta=dict(graph=GROUPS,assignment_source=cohort[-1],epochs=EPOCHS,batch=BATCH,encoder=encoder_spec)
    inputs,starts,resources,all_rows={}, {}, [], []
    for sp in SOURCES:
        folder=pilot/("transfer_"+sp)
        top,all_scores=verified(folder)
        expected=dict(meta,source=sp,head_seed=seed,encoder_seed=INITIAL)
        if (any(top[k]!=v for k,v in expected.items()) or len(all_scores)!=32*len(origins)
                or top.get("slot",0)!=slot):
            raise ValueError("Unexpected transfer pilot")
        inputs[sp]=top["scores_sha256"]
        scores=[]
        for origin in origins:
            for tag,q in plans:
                if tag["source"]!=sp or tag["method"] not in FILTERS:
                    continue
                if tag["seed"]!=seed or len(q["train"])!=550:
                    raise ValueError("Seed or update budget mismatch")
                orders=epoch_order(len(q["train"]),EPOCHS,seed)
                checks=dict(meta,gpu=top["gpu"],commit=top["commit"],updates=440,
                            order_sha256=hashlib.sha256(orders.astype("<i8").tobytes()).hexdigest())
                for mode in MODES:
                    for tune in (0,1):
                        detail=dict(tag,origin=origin,tune=tune)
                        name=f"{origin}_{tag['method']}_{mode}_{tune}"
                        m,batch,rows=audit_fit(folder/name,detail,mode,q,y,checks)
                        for k,v in (("head",m["start_head"]),(origin,m["start_encoder"]),("torch",m["torch"])):
                            if starts.setdefault(k,v)!=v:
                                raise ValueError("Unpaired starts or PyTorch version")
                        resources.append(dict(source=sp,fit=name,**{k:m[k] for k in
                            ("gpu","torch","seconds","updates","supervised_parameters","backbone_parameters")}))
                        scores.extend(batch)
                        all_rows.extend(rows)
        if scores!=all_scores:
            raise ValueError("Changed top-level scores")
    if len(all_rows)!=320*len(origins) or starts.get("random")==starts["pretrained"]:
        raise ValueError("Incomplete pilot")
    result=contrasts(all_rows)
    out.mkdir(exist_ok=False)
    table(out/"resources.tsv",resources)
    table(out/"tissues.tsv",[r for r in all_rows if r["tissue"]!="macro"])
    table(out/"macro.tsv",[r for r in all_rows if r["tissue"]=="macro"])
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.tsv")}
    save(out,result,inputs=inputs,files=files,starts=starts,slot=slot,**meta,
         note="One allocation, no inference. Split contrasts are 7/25 minus family.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","baseline","pilot","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--slot",type=int,default=0)
    run(**vars(p.parse_args()))
