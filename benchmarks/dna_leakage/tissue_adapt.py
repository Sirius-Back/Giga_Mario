"""Evaluate sparse cross-genome support with frozen outputs or matched fine-tuning."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from tissue_data import ASSAYS
from tissue_fit import net,features,inputs,sets
from tissue_groups import DIRECTIONS
from zsv import save


def evaluate(y,p,q):
    for i,assay in enumerate(ASSAYS):
        sl=slice(4*i,4*i+4)
        scores={}
        for name in ("val","test","zsv"):
            idx=q[name]
            obs=y[idx,sl]
            loss=np.square(obs-p[idx,sl])
            scores[name]=loss.mean()
            if name=="zsv":
                for label,n in (("one",1),("all",4),("none",0)):
                    mask=obs.sum(1)==n
                    scores[label+"_n"]=int(mask.sum())
                    scores[label]=loss[mask].mean() if mask.any() else ""
        yield dict(assay=assay,**scores,gap=scores["zsv"]-scores["val"])


def adapt(x,y,q,base,state,k):
    import torch
    if not k:
        yield "frozen",base
        return
    ids=q["support"][:k]
    yield "mean",np.broadcast_to(y[ids].mean(0),y.shape)
    yield "offset",(base+(y[ids]-base[ids]).mean(0)).clip(0,1)
    model=net()
    model.load_state_dict(state["state"])
    mu,sd=state["mu"],state["sd"]
    xx=torch.tensor(features(x,q["train"]),dtype=torch.float32)
    yy=(torch.tensor(y[ids],dtype=torch.float32)-mu)/sd
    with torch.no_grad():
        np.testing.assert_array_equal((model(xx)*sd+mu).clamp(0,1).numpy(),base)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        loss=((model(xx[ids])-yy)**2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p=(model(xx)*sd+mu).clamp(0,1).numpy().astype(float)
    yield "finetune",p


def run(root,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.manual_seed(1533)
    results=[]
    out.mkdir()
    inputs_used={}
    for arm in ("naive","family"):
        fm,rc=verified(root/arm)
        inputs_used[arm]=fm["scores_sha256"]
        for j in range(5):
            meta,rows,x,y=inputs(root,j)
            if meta["scores_sha256"]!=fm["cohort"]:
                raise ValueError("Membership")
            for sp in DIRECTIONS:
                with np.load(root/f"groups/{j}/{arm}/training.npz") as f:
                    q=sets(rows,sp,f[sp])
                folder=root/arm/f"{j}_{sp}_shared"
                state=torch.load(folder/"fixed.pt",weights_only=True)
                if state["epoch"]!=250:
                    raise ValueError("Checkpoint")
                base=np.load(folder/"fixed.npy")
                samples=np.random.default_rng([1533,j]).permutation(q["support"])
                codes={}
                for k in (0,16,64):
                    for mode,p in adapt(x,y,dict(q,support=samples),base,state,k):
                        if not np.isfinite(p).all():
                            raise ValueError("Invalid prediction")
                        codes[f"{mode}_{k}"]=p
                        for rec in evaluate(y,p,q):
                            results.append(dict(panel=j,source=sp,method=arm,mode=mode,n=k,**rec))
                np.savez_compressed(out/f"{arm}_{j}_{sp}.npz",support=samples,**codes)
    save(out,results,cohort=meta["scores_sha256"],models=inputs_used,seed=1533)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
