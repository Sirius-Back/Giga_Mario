"""Exploratory recalibration of a frozen MPRA predictor on quarantined inserts."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
from intervention import verified
from k562_train import build, evaluate, flatten
from zsv import save


def extra(group,used,n=256):
    sizes=Counter(group)
    rng=np.random.default_rng(1502)
    chosen={}
    for i in rng.permutation(len(group)):
        g=group[i]
        if g not in used and sizes[g]<=25:
            chosen.setdefault(g,i)
    if len(chosen)<5*n:
        raise ValueError("Too few calibration families")
    return np.array(list(chosen.values())[:5*n]).reshape(5,n)


def run(root,out):
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base,records=verified(root/"assays")
    fm,folds=verified(root/"folds")
    info,original=verified(root/"mpra")
    if info["folds"]!=fm["scores_sha256"] or fm["source"]!=base["scores_sha256"] or "survey" not in base:
        raise ValueError("Wrong assay linkage")
    path=root/"assays/survey.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=base["survey"]:
        raise ValueError("Survey digest")
    with np.load(path) as f:
        group=f["group"]
    used=set()
    for r in folds:
        with np.load(root/"folds"/r["panel"]/(r["method"]+".npz")) as f:
            used.update(group[f["index"]])
    support=extra(group,used)
    results=[]
    out.mkdir()
    np.save(out/"indices.npy",support)
    y=np.array([float(r["mpra"]) for r in records])
    for row in original:
        j,m=int(row["panel"]),row["method"]
        name=f"{j}_{m}"
        folder=root/"mpra"/name
        state=torch.load(folder/"final.pt",weights_only=True)
        model=build("mpra",root)
        model.load_state_dict(state["model"])
        model.eval()
        def pred(q):
            a=np.array([["ACGT".index(v) for v in records[i]["dna"]] for i in q])
            x=torch.tensor(np.eye(4)[a].transpose(0,2,1),dtype=torch.float32).contiguous()
            with torch.no_grad():
                p=np.concatenate([model(b).numpy() for b in x.split(128)])
            return p.astype(float)*state["sd"]+state["mean"]
        with np.load(folder/"pred.npz") as f:
            idx,role,p=f["index"],f["role"],f["p"]
        np.testing.assert_array_equal(p,pred(idx))
        fit=support[j]
        pfit=pred(fit)
        offset,slope=np.linalg.lstsq(np.column_stack([np.ones(len(fit)),pfit]),y[fit],rcond=None)[0]
        adjusted=offset+slope*p
        stats,=flatten(evaluate({"primary":(y[idx],None)},role,adjusted,None))
        results.append(dict(panel=j,method=m,slope=slope,offset=offset,**stats))
        np.savez_compressed(out/(name+".npz"),calibration=pfit,adjusted=adjusted)
    save(out,results,source=info["scores_sha256"],budget=support.shape[1],seed=1502,
         indices=hashlib.sha256((out/"indices.npy").read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
