"""Cross-species shared versus separate assay heads, with training-only matching."""
import argparse
from pathlib import Path
import hashlib
import time

import numpy as np

from intervention import verified
from tissue_data import ASSAYS
from tissue_groups import ARMS,DIRECTIONS
from zsv import save

MODES=(*ASSAYS,"shared")
EPOCHS=250


def net():
    import torch.nn as nn
    return nn.Sequential(nn.Linear(261,128),nn.ReLU(),nn.Linear(128,8))


def inputs(root,j):
    meta,allrows=verified(root/"panels")
    fm,features=verified(root/"features")
    rows=[r for r in allrows if int(r["panel"])==j]
    f=root/f"features/{j}.npz"
    if fm["cohort"]!=meta["scores_sha256"] or hashlib.sha256(f.read_bytes()).hexdigest()!=features[j]["sha"]:
        raise ValueError("Feature mismatch")
    with np.load(f) as z:
        return meta,rows,z["x"],z["y"].astype(float)


def sets(rows,source,tr):
    subset=dict(train=np.array(tr))
    for role in ("val","test","zsv","support","source_val"):
        name="support" if role=="source_val" else role
        subset[role]=np.array([i for i,r in enumerate(rows) if r["role"]==name and
                               (r["species"]==source)==(role=="source_val")])
    ids={k:{rows[i]["block"] for i in v} for k,v in subset.items()}
    if any(len(ids[k])!=len(v) or not len(v) for k,v in subset.items()):
        raise ValueError("Missing or repeated families")
    for k in ("zsv","support"):
        if any(ids[k]&ids[t] for t in ("val","test","train","support","zsv") if k!=t):
            raise ValueError("External or support contamination")
    if any(rows[i]["species"]!=source for i in tr):
        raise ValueError("Source drift")
    return subset


def select(mode):
    return [i for i in range(8) if mode in (ASSAYS[i//4],"shared")]


def features(x,tr):
    center=x[tr].mean(0)
    scale=x[tr].std(0)
    z=(x-center)/np.where(scale>1e-8,scale,1.)
    z[:,:5]*=5.
    return np.clip(z,-20.,20.)


def scores(y,p,subset,mode):
    for i,assay in enumerate(ASSAYS):
        if mode not in (assay,"shared"):
            continue
        cols=slice(4*i,4*i+4)
        mu=y[subset["train"],cols].mean(0)
        values={}
        for k,q in subset.items():
            yy=y[q,cols]
            loss=(yy-p[q,cols])**2
            values[k]=float(loss.mean())
            values[k+"_null"]=float(np.mean((yy-mu)**2))
        yield dict(assay=assay,**values,gap=values["zsv"]-values["val"],
                   source_gap=values["zsv"]-values["source_val"])


def fit(x,y,subset,mode,seed,folder):
    import torch
    start=time.monotonic()
    torch.manual_seed(seed)
    tr=subset["train"]
    xx=torch.tensor(features(x,tr),dtype=torch.float32)
    cols=select(mode)
    yy=torch.tensor(y[tr][:,cols],dtype=torch.float32)
    mu=yy.mean(0)
    sd=yy.std(0,unbiased=False)
    if (sd==0).any():
        raise ValueError("Constant outcome")
    yy=(yy-mu)/sd
    model=net()
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    def predict(m):
        with torch.no_grad():
            return (m(xx)[:,cols]*sd+mu).clamp(0,1).numpy().astype(float)
    folder.mkdir()
    history=[]
    reached=False
    for epoch in range(1,EPOCHS+1):
        opt.zero_grad(set_to_none=True)
        objective=((model(xx[tr])[:,cols]-yy)**2).mean()
        if not torch.isfinite(objective):
            raise ValueError("Nonfinite loss")
        objective.backward()
        opt.step()
        with torch.no_grad():
            raw=((model(xx[tr])[:,cols]-yy)**2).mean(0).numpy()
        history.append(raw)
        match=not reached and max(raw)<=.01
        if not match and epoch!=EPOCHS:
            continue
        for stage in (["matched"] if match else [])+(["fixed"] if epoch==EPOCHS else []):
            reached|=match
            path=folder/(stage+".pt")
            torch.save(dict(state=model.state_dict(),seed=seed,epoch=epoch,mu=mu,sd=sd),path)
            pred=predict(model)
            other=net()
            other.load_state_dict(torch.load(path,weights_only=True)["state"])
            np.testing.assert_array_equal(pred,predict(other))
            p=np.full(y.shape,np.nan)
            p[:,cols]=pred
            np.save(folder/(stage+".npy"),p)
            for rec in scores(y,p,subset,mode):
                yield dict(mode=mode,stage=stage,epoch=epoch,max_train_ratio=max(raw),
                           seconds=time.monotonic()-start,**rec)
    np.save(folder/"history.npy",history)


def run(root,arm,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    out.mkdir()
    results=[]
    attempted=[]
    for j in range(5):
        base,rows,x,y=inputs(root,j)
        path=root/f"groups/{j}/{arm}"
        gm,cohort=verified(path)
        if gm["cohort"]!=base["scores_sha256"]:
            raise ValueError("Wrong grouping input")
        for r in cohort:
            attempted.append(r)
            if r["status"]!="ok":
                continue
            sp=r["source"]
            with np.load(path/"training.npz") as f:
                subset=sets(rows,sp,f[sp])
            seed=15210+2*j+DIRECTIONS.index(sp)
            for mode in MODES:
                d=out/f"{j}_{sp}_{mode}"
                for rec in fit(x,y,subset,mode,seed,d):
                    results.append(dict(panel=j,source=sp,method=arm,seed=seed,**rec))
        print(arm,j,len(results),flush=True)
    if not results:
        import json
        (out/"unavailable.json").write_text(json.dumps(attempted))
        return
    save(out,results,cohort=base["scores_sha256"],attempts=attempted,
         epochs=EPOCHS,torch=torch.__version__,method=arm)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=ARMS,required=True)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
