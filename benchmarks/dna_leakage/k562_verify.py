"""Audit experimental endpoints from per-insert predictions, independently of fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from intervention import verified
from zsv import save

ARMS={"random","hf_w5_t20","hf_w7_t25","union"}
KEYS={"chip":{"primary":"chip_alt","alternate":"chip"},
      "atac":{"primary":"atac","alternate":"atac_alt"}}


def check(condition,message):
    if not condition:
        raise ValueError(message)


def compare(y,p,role,result,primary=None):
    check(y.shape==p.shape==role.shape and y.ndim==1,"Invalid prediction shape")
    null=np.mean((y if primary is None else primary)[role=="train"])
    losses={}
    for k in ("train","val","test","zsv"):
        mask=role==k
        check(mask.any(),"Missing predictions")
        losses[k]=np.mean((y[mask]-p[mask])**2)
        losses[k+"_null"]=np.mean((y[mask]-null)**2)
    losses["gap"]=losses["zsv"]-losses["val"]
    losses["test_gap"]=losses["zsv"]-losses["test"]
    for k,v in losses.items():
        check(np.isfinite(v) and abs(float(result[k])-v)<1e-10,"Score mismatch "+k)
    return losses


def run(root,out):
    base,rows=verified(root/"assays")
    fm,folds=verified(root/"folds")
    if "survey" in base:
        from unique_loci import select
        check(len(select(rows,{}))==len(rows),"Replicated insert")
    keys={(str(i),m) for i in range(5) for m in ARMS}
    check(len(folds)==20 and {(f["panel"],f["method"]) for f in folds}==keys,"Missing fold")
    expected={(f["panel"],f["method"]) for f in folds if f["status"]=="ok"}
    profiles=root/"assays/profiles.npz"
    check(hashlib.sha256(profiles.read_bytes()).hexdigest()==base["profiles"],"Profile digest")
    check(fm["source"]==base["scores_sha256"],"Assay mismatch")
    with np.load(profiles) as f:
        np.testing.assert_array_equal(f["ids"],[r["id"] for r in rows])
        tracks={k:np.log1p(f[k].astype(float).mean(1)) for k in f.files if k!="ids"}
    tracks["mpra"]=np.array([float(r["mpra"]) for r in rows])
    with np.load(root/"folds/graph.npz") as f:
        group=f["group"]
    frozen={}
    owners={}
    scores=[]
    sources={}
    for task in ("mpra","chip","atac"):
        info,data=verified(root/task)
        sources[task]=info["scores_sha256"]
        check(info["folds"]==fm["scores_sha256"] and info["source"]==fm["source"],"Linkage")
        mapping=KEYS.get(task,{"primary":"mpra"})
        targets={(i,m,a) for i,m in expected for a in mapping}
        for row in data:
            i,m,a=row["panel"],row["method"],row["assay"]
            targets.remove((i,m,a))
            d=root/task/(i+"_"+m)
            check(int(row["seed"])==14860+int(i) and row["task"]==task,"Training metadata")
            log=[json.loads(line) for line in (d/"epochs.jsonl").read_text().splitlines()]
            check([r["epoch"] for r in log]==list(range(1,21)),"Truncated epochs")
            with np.load(d/"pred.npz") as pred,np.load(root/"folds"/i/(m+".npz")) as fold:
                idx,role=pred["index"],pred["role"]
                for k in ("index","role"):
                    np.testing.assert_array_equal(pred[k],fold[k])
                if task!="mpra":
                    q=pred["profile"]
                    check(q.shape==(len(idx),100) and (q>=0).all(),"Shape mismatch")
                    np.testing.assert_allclose(q.sum(1),1,atol=2e-6)
                check(len(set(idx))==len(idx)==fm["size"] and min(idx)>=0 and max(idx)<len(rows),"IDs")
                for t,r in zip(idx,role):
                    owner=(i,r=="zsv")
                    check(owners.setdefault(group[t],owner)==owner,"Component crossing")
                for subset in (True,False):
                    subset_ids=set(idx[(role=="zsv")==subset])
                    check(frozen.setdefault((i,subset),subset_ids)==subset_ids,"Query drift")
                losses=compare(tracks[mapping[a]][idx],pred["p"],role,row,tracks[mapping["primary"]][idx])
                for k in ("train","val","test","zsv"):
                    check(abs(log[-1]["scores"][a][k]["mse"]-losses[k])<1e-10,"Wrong epoch")
            digest=lambda name:hashlib.sha256((d/name).read_bytes()).hexdigest()
            scores.append(dict(panel=i,method=m,task=task,assay=a,**losses,
                               predictions=digest("pred.npz"),weights=digest("final.pt"),
                               history=digest("epochs.jsonl")))
        check(not targets,"Missing result")
    out.mkdir()
    save(out,scores,folds=fm["scores_sha256"],sources=sources,components=len(owners),
         attempts=len(keys),completed=len(expected))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
