"""Evaluate the frozen reciprocal splits on unused target families."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from frozen_tissue import load,source_order,EXTERNAL,COHORT,visible
from intervention import verified
from tissue_data import ASSAYS,TISSUES
from tissue_diagnostic import auc
from tissue_features import features as sequence_features,matrices
from tissue_fit import features,inputs,select,MODES
from tissue_groups import DIRECTIONS
from tissue_pool import kin
from zsv import save

ROLES=("train","source_val","val","test","zsv")
MODELS=("tissue_mlp","nt_pre","nt_random","cad","cad_random")


def dataset(root,model,*,snapshot=None):
    rows,groups=load(root)
    y=np.array([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in rows],dtype=float)
    if model=="tissue_mlp":
        panels=[inputs(root.parent/"20261228_v06",j) for j in range(5)]
        np.testing.assert_array_equal(y[:8500],np.vstack([u[3] for u in panels]))
        mats=matrices(root.parent.parent/"realistic_panel/raw/jaspar_vertebrates_meme.txt")
        x=np.vstack([u[2] for u in panels]+[sequence_features([r["dna"] for r in rows[8500:]],mats)])
    else:
        p=root/("cad_pre" if model=="cad" else model)
        if snapshot is not None:
            p=snapshot
        meta,info=verified(p)
        if meta["external"]!=EXTERNAL or meta["cohort"]!=COHORT or meta["random"]!=model.endswith("_random"):
            raise ValueError("Frozen cohort")
        if hashlib.sha256((p/"features.npz").read_bytes()).hexdigest()!=info[0]["sha"]:
            raise ValueError("Features digest")
        with np.load(p/"features.npz") as f:
            np.testing.assert_array_equal(f["index"],visible(groups))
            x=np.full((len(y),f["x"].shape[1]),np.nan)
            x[f["index"]]=f["x"]
    return rows,groups,x,y


def gc_control(g,order,gc):
    pool=np.random.default_rng(order).permutation(g["family"])
    eligible=np.ones(len(pool),dtype=bool)
    idx=[]
    for i in dict(source_order(g,order))["hf_w7_t25"]:
        j=np.argmin(np.where(eligible,abs(gc[pool]-gc[i]),np.inf))
        idx.append(pool[j])
        eligible[j]=False
    return np.asarray(idx)


def design(rows,g,sp,tr):
    q={k:g[k] for k in ROLES[1:]}
    q["train"]=np.array(tr)
    blocks={}
    for k in ROLES:
        idx=q[k]
        source=k in ("train","source_val")
        blocks[k]={rows[i]["block"] for i in idx}
        expected=dict(train=550,source_val=150,val=425,test=425,zsv=300 if sp=="human" else 276)
        if (len(blocks[k])!=len(idx) or len(idx)!=expected[k] or
            any((rows[i]["species"]==sp)!=source for i in idx)):
            raise ValueError("Invalid cohort")
    for i,k in enumerate(ROLES):
        for other in ROLES[i+1:]:
            if k=="train" and other in ("val","test"):
                continue
            if blocks[k]&blocks[other]:
                raise ValueError("Family leak")
    if len(set(np.concatenate(list(q.values()))))!=sum(map(len,q.values())):
        raise ValueError("Duplicate record")
    return q


def transform(x,tr,traditional):
    if traditional:
        return features(x,tr)
    mu=x[tr].mean(0)
    sd=x[tr].std(0)
    return ((x-mu)/np.where(sd>1e-8,sd,1.)).clip(-20,20)


def gate(r):
    for k in ROLES:
        if not (r[k]<r[k+"_null"]):
            return False
    return all(r[k+"_auc"]>.5 for k in ("val","test","zsv"))


def report(y,p,mu,q):
    rec={}
    for k,idx in q.items():
        obs=y[idx]
        rec[k]=float(np.square(p[idx]-obs).mean())
        rec[k+"_null"]=float(np.square(mu-obs).mean())
        rec[k+"_rate"]=float(obs.mean())
        values=[auc(obs[:,i],p[idx,i]) for i in range(4)]
        rec[k+"_auc"]=np.mean([v for v in values if v!=""]) if all(v!="" for v in values) else float("nan")
    rec["gap"]=rec["zsv"]-rec["val"]
    rec["test_gap"]=rec["zsv"]-rec["test"]
    rec["pass_skill"]=int(gate(rec))
    return rec


def fit(x,y,q,mode,seed,traditional,folder,boot=False):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    ids=np.unique(np.concatenate(list(q.values())))
    local={k:np.searchsorted(ids,v) for k,v in q.items()}
    y=y[ids]
    tr=local["train"]
    xx=torch.tensor(transform(x[ids],tr,traditional),dtype=torch.float32)
    cols=select(mode)
    yy=torch.tensor(y[tr][:,cols],dtype=torch.float32)
    mu=yy.mean(0)
    sd=yy.std(0,unbiased=False)
    if (sd==0).any() or not torch.isfinite(xx).all():
        raise ValueError("Missing classes or covariates")
    yy=(yy-mu)/sd
    model=nn.Sequential(nn.Linear(xx.shape[1],128),nn.ReLU(),nn.Linear(128,8))
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    assays=[a for a in ASSAYS if mode in (a,"shared")]
    best={a:np.inf for a in assays}
    picked={}
    history=[]
    records={}
    states={}
    for epoch in range(1,51):
        opt.zero_grad(set_to_none=True)
        loss=((model(xx[tr])[:,cols]-yy)**2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            p=(model(xx)[:,cols]*sd+mu).clamp(0,1).numpy().astype(float)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite loss")
        for i,a in enumerate(assays):
            t=y[:,select(a)]
            pred=p[:,4*i:4*i+4]
            err=np.square(t-pred).mean(1)
            trace=[err[local[k]].mean() for k in ROLES]
            history.append([epoch,i,*trace])
            objective=trace[1]
            if objective<best[a]:
                best[a]=objective
                picked[a]=epoch
                records[a,"selected"]=pred.copy()
                if not boot:
                    states[a]={key:v.detach().clone() for key,v in model.state_dict().items()}
            if epoch==50 and not boot:
                records[a,"last"]=pred.copy()
    folder.mkdir()
    if not boot:
        torch.save(dict(states=states,final=model.state_dict(),seed=seed,mu=mu,sd=sd,epochs=picked),folder/"states.pt")
    data=dict(history=history,ids=ids,**local)
    for (a,stage),pred in records.items():
        obs=y[:,select(a)]
        mean=obs[tr].mean(axis=0)
        data[a+"_"+stage]=pred.astype("f")
        stats=report(obs,pred,mean,local)
        yield dict(assay=a,stage=stage,epoch=picked[a] if stage=="selected" else 50,**stats)
    np.savez(folder/"predictions.npz",**data)


def run(root,model,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows,groups,x,y=dataset(root,model)
    gc=np.array([(r["dna"].count("G")+r["dna"].count("C"))/300 for r in rows])
    out.mkdir()
    planned=[]
    reference=model=="tissue_mlp"
    for sp,g in groups.items():
        for seed in range(155400,155420 if reference else 155401):
            arms=dict(source_order(g,seed))
            if reference:
                arms["family_gc"]=gc_control(g,seed,gc)
            for m,tr in arms.items():
                q=design(rows,g,sp,tr)
                counts={k+"_kin":kin(rows,q,tr,k) for k in ("val","test","zsv")}
                if counts["zsv_kin"] or (m.startswith("family") and any(counts.values())):
                    raise ValueError("Unexpected crossing")
                if not np.all(y[tr].std(0)>0):
                    raise ValueError("One-class train")
                item=dict(model=model,source=sp,method=m,allocation=seed,gc=gc[tr].mean(),**counts)
                planned.append((item,q))
    results=[]
    for item,q in planned:
        for mode in (MODES if item["allocation"]==155400 and item["method"]!="family_gc" else ("shared",)):
            folder=out/f"{item['source']}_{item['allocation']}_{item['method']}_{mode}"
            for rec in fit(x,y,q,mode,15520,reference,folder):
                results.append(dict(**item,mode=mode,**rec))
        if len(results)%40==0:
            print(model,len(results),flush=True)
    save(out,results,cohort=COHORT,external=EXTERNAL,network=15520,epochs=50,model=model,
         torch=torch.__version__,history=["epoch","assay_index",*ROLES])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    run(**vars(p.parse_args()))
