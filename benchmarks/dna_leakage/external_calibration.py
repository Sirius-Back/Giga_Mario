"""Post hoc Brier diagnostics and a small, disjoint target calibration set."""
import argparse
from pathlib import Path
import numpy as np
from external_fit import dataset,transform,select,COHORT,EXTERNAL,ROLES
from intervention import verified
from tissue_diagnostic import auc
from zsv import save


def decomposition(y,p):
    # Diagnostic PAV scores on the evaluation data are never used as forecasts.
    _,idx,count=np.unique(p,return_inverse=True,return_counts=True)
    total=np.bincount(idx,weights=y)
    stack=[]
    for n,s in zip(count,total):
        while stack and stack[-1][1]*n>s*stack[-1][0]:
            m,t=stack.pop()
            n+=m
            s+=t
        stack.append((n,s))
    opt=sum(s*(1.-s/n) for n,s in stack)/len(y)
    unc=y.var()
    return np.square(y-p).mean()-opt,unc-opt,unc


def affine(x,y):
    # Per-tissue affine correction with slope shrunk toward one, no order reversal.
    mx=x.mean(0)
    my=y.mean(0)
    slope=(((x-mx)*(y-my)).sum(0)+1.)/(np.square(x-mx).sum(0)+1.)
    slope=np.maximum(0.,slope)
    return my-slope*mx,slope


def support(rows,eligible,used,seed):
    blocks={rows[i]["block"] for i in used}
    extra={rows[i]["block"] for i in eligible}
    if len(extra)!=len(eligible) or extra & blocks or len(extra)<64:
        raise ValueError("Support contamination or size")
    return np.random.default_rng(seed).permutation(eligible)[:64]


def run(root,out):
    import torch
    import torch.nn as nn
    torch.set_num_threads(2)
    base,scores=verified(root/"tissue_mlp")
    if base["cohort"]!=COHORT or base["external"]!=EXTERNAL:
        raise ValueError("Source")
    rows,groups,x,y=dataset(root,"tissue_mlp")
    y=y[:,select("ctcf")]
    results=[]
    for s in scores:
        if (s["source"]!="mouse" or s["assay"]!="ctcf" or s["mode"]!="shared" or
                s["stage"]!="selected" or s["method"] not in ("family","hf_w7_t25")):
            continue
        path=root/"tissue_mlp"/("mouse_"+s["allocation"]+"_"+s["method"]+"_shared")
        with np.load(path/"predictions.npz") as f:
            ids=f["ids"]
            q={k:ids[f[k]] for k in ROLES}
            expected=f["ctcf_selected"]
        checkpoint=torch.load(path/"states.pt",map_location="cpu",weights_only=True)
        model=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,8))
        model.load_state_dict(checkpoint["states"]["ctcf"])
        if checkpoint["epochs"]["ctcf"]!=int(s["epoch"]):
            raise ValueError("Epoch mismatch")
        with torch.no_grad():
            z=torch.tensor(transform(x,q["train"],True),dtype=torch.float32)
            p=(model(z)*checkpoint["sd"]+checkpoint["mu"]).clamp(0,1).numpy()[:,select("ctcf")].astype(float)
        np.testing.assert_allclose(p[ids],expected,atol=2e-6,rtol=0.)
        mu=y[q["train"]].mean(0)
        for k in ("val","test","zsv"):
            obs=y[q[k]]
            raw=p[q[k]]
            e=np.square(obs-raw).mean()
            np.testing.assert_allclose(e,float(s[k]),rtol=0,atol=1e-7)
            m,d,u=np.mean([decomposition(a,b) for a,b in zip(obs.T,raw.T)],axis=0)
            np.testing.assert_allclose(m-d+u,e)
            for seed in range(156700,156720):
                tr=support(rows,groups["mouse"]["support"],ids,seed)
                intercept,slope=affine(p[tr],y[tr])
                pred=(intercept+slope*raw).clip(0,1)
                results.append(dict(method=s["method"],allocation=s["allocation"],seed=seed,role=k,
                                    raw=e,miscalibration=m,discrimination=d,uncertainty=u,
                                    train_mean=np.square(mu-obs).mean(),
                                    support_mean=np.square(y[tr].mean(0)-obs).mean(),
                                    calibrated=np.square(pred-obs).mean(),
                                    auc=np.mean([auc(a,b) for a,b in zip(obs.T,pred.T)])))
    if len(results)!=2400:
        raise ValueError("Missing comparisons")
    out.mkdir()
    save(out,results,cohort=COHORT,external=EXTERNAL,source=base["scores_sha256"],n=64,
         mode="Exploratory CTCF mouse to human. Crossed allocation and support draws.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
