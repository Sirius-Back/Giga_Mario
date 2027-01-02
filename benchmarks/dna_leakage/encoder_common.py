"""Evaluate the two archived encoder pilots at one shared source-selected epoch."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import hashlib
import math

import numpy as np

from intervention import verified
from refit_ledger import require
from zsv import save

ARCHS=("nt","ph")
FILTERS=("family","hf_w7_t25")
ROLES=("train","source_val","val","test","zsv")
KEY=("source","origin","tune","assay")


def common(curves,assay):
    expected={(a,m,f) for a in ARCHS for m in (assay,"shared") for f in FILTERS}
    require(curves.keys()==expected,"Incomplete eight-model panel")
    losses=[]
    for k in sorted(expected):
        curve=curves[k]
        require(len(curve)==20 and set(curve)==set(range(1,21)),"Incomplete history")
        losses.append([float(curve[i]["source_val"]) for i in range(1,21)])
    x=np.array(losses)
    require(np.isfinite(x).all() and (x>=0).all() and (x<=1).all(),"Invalid source loss")
    return int(np.argmin(x.mean(0)))+1


def evaluate(row):
    x={k+suffix:float(row[k+suffix]) for k in ROLES for suffix in ("","_auc","_null")}
    require(all(math.isfinite(v) and 0<=v<=1 for v in x.values()),"Invalid measurement")
    require(x["source_val_null"]>0,"Undefined source scale")
    learned=all(x[k]<x[k+"_null"] for k in ROLES[:-1]) and all(x[k+"_auc"]>.5 for k in ("val","test"))
    for role,field in (("val","gap"),("test","test_gap")):
        gap=x["zsv"]-x[role]
        require(abs(gap-float(row[field]))<1e-10,"Inconsistent gap")
        x[field]=gap
        x["absolute_"+field]=abs(gap)
    return dict(learned=int(learned),skill=1-x["source_val"]/x["source_val_null"],**x)


def collect(root,arch,groups,assignments):
    audit,_=verified(root/"audit")
    info,_=verified(root/"common")
    require(info["source"]==audit["scores_sha256"] and info["slot"]==0 and len(info["histories"])==48,
            "Unlinked four-model audit")
    for sp in ("mouse","human"):
        folder=root/("transfer_"+sp)
        top,records=verified(folder)
        require(len(records)==64 and top["scores_sha256"]==audit["inputs"][sp] and top["source"]==sp
                and top["batch"]==25 and top["epochs"]==20 and top["head_seed"]==15520
                and top["encoder"]==audit["encoder"],"Changed allocation")
        require(("model.safetensors" in top["encoder"])==(arch=="nt"),"Incorrect encoder")
        seen=set()
        for r in records:
            label=(r["source"],r["origin"],r["tune"],r["assay"],r["mode"],r["method"])
            require(label+(r["stage"],) not in seen and r["stage"] in ("selected","last")
                    and r["source"]==sp and r["origin"] in ("random","pretrained") and r["tune"] in ("0","1")
                    and r["assay"] in ("atac","ctcf") and r["method"] in FILTERS
                    and r["mode"] in ("shared",r["assay"]),"Unexpected fit")
            seen.add(label+(r["stage"],))
            fields=("seed","order","assignment","train_n","unique_train","val_kin","test_kin","zsv_kin")
            values=tuple(r[k] for k in fields)
            require(values==assignments.setdefault((sp,r["method"]),values)
                    and values[:2]==("15520","155400") and values[3:5]==("550","550")
                    and values[-1]=="0","Different role allocation")
            if r["stage"]!="selected":
                continue
            name="_".join(r[k] for k in ("origin","method","mode","tune"))
            path=folder/name/"history.tsv"
            require(hashlib.sha256(path.read_bytes()).hexdigest()==info["histories"][folder.name+"/"+name],
                    "Changed learning curve")
            with path.open() as f:
                rows=[x for x in csv.DictReader(f,delimiter="\t") if x["assay"]==r["assay"]]
            require(len(rows)==20,"Duplicate or missing epoch")
            groups[label[:4]][arch,r["mode"],r["method"]]={int(x["epoch"]):x for x in rows}
    return audit


def run(nt,ph,out):
    groups=defaultdict(dict)
    assignments={}
    a,b=[collect(root,arch,groups,assignments) for root,arch in ((nt,"nt"),(ph,"ph"))]
    require(len(groups)==16 and a["graph"]==b["graph"] and a["assignment_source"]==b["assignment_source"]
            and a["starts"]["head"]==b["starts"]["head"],"Unpaired pilots")
    scores=[]
    for k,curves in sorted(groups.items()):
        epoch=common(curves,k[-1])
        for arch,mode,method in sorted(curves):
            v=assignments[k[0],method]
            scores.append(dict(zip(KEY,k),arch=arch,mode=mode,method=method,epoch=epoch,
                               assignment=v[2],val_kin=v[5],test_kin=v[6],zsv_kin=v[7],
                               **evaluate(curves[arch,mode,method][epoch])))
    out.mkdir()
    save(out,scores,graph=a["graph"],nt=a["scores_sha256"],ph=b["scores_sha256"],
         note="One source minimum over eight macro histories. No tissue forecasts at the joint stop.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("nt","ph","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
