"""Train public MPRA-LegNet or BPNet classes on the frozen K562 folds."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata

from assay_outcomes import outcomes
from intervention import verified
from zsv import save

LEG="8a5650b788662db07fda0e82566697b0aa1b81a1e6ff7a53448f138d00c40975"
BP="6d2488564f7cbae021e156eb4298b9346897f9aa43cf2d7b7d0456dc5a02f54d"
ROLES=("train","val","test","zsv")


def build(task,root):
    if task=="mpra":
        path=root/"input/legnet/model.py"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=LEG:
            raise ValueError("Unexpected LegNet version")
        spec=importlib.util.spec_from_file_location("public_legnet",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.LegNet(in_ch=4,stem_ch=16,stem_ks=5,ef_ks=3,ef_block_sizes=[16,24,32],
                             pool_sizes=[2,2,2],resize_factor=2)
    from bpnetlite import bpnet
    if hashlib.sha256(Path(bpnet.__file__).read_bytes()).hexdigest()!=BP:
        raise ValueError("Unexpected BPNet version")
    return bpnet.BPNet(n_filters=32,n_layers=4,n_outputs=1,n_control_tracks=0,trimming=50)


def corr(x,y):
    a=x-x.mean()
    b=y-y.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float((a@b)/den) if den else None


def summary(y,p,center):
    d=np.square(y-p).mean()
    return dict(mse=float(d),mae=float(np.abs(y-p).mean()),rmse=float(np.sqrt(d)),
                pearson=corr(y,p),spearman=corr(rankdata(y),rankdata(p)),
                null=float(np.square(y-center).mean()),r2=float(1-d/y.var()) if y.var() else None)


def js(a,b):
    avg=(a+b)*.5
    def kl(x):
        return np.sum(x*(np.log(np.maximum(x,1e-30))-np.log(np.maximum(avg,1e-30))),axis=1)
    return float(.5*(kl(a)+kl(b)).mean())


def evaluate(targets,role,p,shape):
    train=role=="train"
    y0,q0=targets["primary"]
    center=y0[train].mean()
    if q0 is not None:
        mean=q0[train & (q0.sum(1)>0)].mean(0,keepdims=True)
    stats={}
    for assay,(y,q) in targets.items():
        by={}
        for name in ROLES:
            keep=role==name
            rec=summary(y[keep],p[keep],center)
            if q is not None:
                ok=keep & (q.sum(1)>0)
                if not ok.any():
                    raise ValueError("No evaluable profile")
                rec.update(shape_n=int(ok.sum()),js=js(q[ok],shape[ok]),null_js=js(q[ok],mean))
            by[name]=rec
        stats[assay]=by
    return stats


def flatten(stats):
    for assay,by in stats.items():
        values={r:by[r]["mse"] for r in ROLES}
        row=dict(assay=assay,**values,gap=values["zsv"]-values["val"],
                 test_gap=values["zsv"]-values["test"])
        for role,metrics in by.items():
            for k,v in metrics.items():
                if k!="mse":
                    row[role+"_"+k]=v
        yield row


def verify_assignment(folder,source,size,name):
    with np.load(folder/f"{name}.npz") as f:
        idx,role,g=f["index"],f["role"],f["group"]
    if len(idx)!=size or len(set(idx))!=size or set(role)!=set(ROLES):
        raise ValueError("Damaged assignments")
    if len(set(zip(role[role!="zsv"],g)))!=len(set(g)):
        raise ValueError("Split component")
    with np.load(folder.parent/"graph.npz") as f:
        group=f["group"][idx]
    if set(group[role=="zsv"])&set(group[role!="zsv"]):
        raise ValueError("External family collision")
    if len({source[i]["dna"] for i in idx})<1:
        raise ValueError("Missing sequence")
    return idx,role


def fit(task,root,folder,x,targets,role,seed):
    import torch
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=build(task,root)
    tr=np.flatnonzero(role=="train")
    y,q=targets["primary"]
    mu,sd=y[tr].mean(),y[tr].std()
    if not sd>0:
        raise ValueError("Degenerate target")
    ytr=torch.tensor((y-mu)/sd,dtype=torch.float32)
    prob=None if q is None else torch.tensor(q,dtype=torch.float32)
    def forward(net,b):
        out=net(x[b])
        if prob is None:
            return out,None
        logit,activity=out
        return activity.flatten(),logit[:,0].log_softmax(-1)
    @torch.no_grad()
    def predict(net):
        net.eval()
        preds=[]
        profiles=[]
        for i in range(0,len(x),128):
            v,z=forward(net,slice(i,i+128))
            preds.append(v.numpy().astype(float)*sd+mu)
            if z is not None:
                profiles.append(z.exp().numpy().astype(float))
        return np.concatenate(preds),np.vstack(profiles) if profiles else None
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=20,eta_min=.0003)
    folder.mkdir()
    with (folder/"epochs.jsonl").open("x") as f:
        for epoch in range(1,21):
            model.train()
            losses=[]
            for b in np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/64))):
                opt.zero_grad(set_to_none=True)
                v,z=forward(model,b)
                loss=(ytr[b]-v).square().mean()
                if z is not None:
                    loss-=.2*(prob[b]*z).sum(1).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                losses.append(loss.item()*len(b))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
            schedule.step()
            p,shape=predict(model)
            stats=evaluate(targets,role,p,shape)
            print(json.dumps(dict(epoch=epoch,objective=sum(losses)/len(tr),scores=stats),
                             allow_nan=False),file=f,flush=True)
    path=folder/"final.pt"
    torch.save(dict(model=model.state_dict(),seed=seed,mean=float(mu),sd=float(sd)),path)
    check=build(task,root)
    check.load_state_dict(torch.load(path,weights_only=True)["model"])
    p2,q2=predict(check)
    np.testing.assert_array_equal(p,p2)
    if shape is not None:
        np.testing.assert_array_equal(shape,q2)
    return stats,p,shape,sum(w.numel() for w in model.parameters())

def run(root,task,out):
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base,records=verified(root/"assays")
    fm,folds=verified(root/"folds")
    path=root/"assays/profiles.npz"
    if fm["source"]!=base["scores_sha256"] or hashlib.sha256(path.read_bytes()).hexdigest()!=base["profiles"]:
        raise ValueError("Source mismatch")
    with np.load(path) as f:
        np.testing.assert_array_equal(f["ids"],[r["id"] for r in records])
        tracks={k:f[k] for k in f.files if k!="ids"}
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    frozen={}
    for r in folds:
        if r["status"]!="ok":
            continue
        j,name=int(r["panel"]),r["method"]
        seed=14860+j
        idx,role=verify_assignment(root/"folds"/str(j),records,fm["size"],name)
        if not np.array_equal(frozen.setdefault(j,idx[role=="zsv"]),idx[role=="zsv"]):
            raise ValueError("External drift")
        rows=[records[i] for i in idx]
        x=np.array([["ACGT".index(v) for v in row["dna"]] for row in rows])
        x=torch.tensor(np.eye(4)[x].transpose(0,2,1),dtype=torch.float32).contiguous()
        target=outcomes(task,rows,{k:v[idx] for k,v in tracks.items()})
        start=time.perf_counter()
        folder=out/f"{j}_{name}"
        stats,p,shape,n=fit(task,root,folder,x,target,role,seed)
        t=time.perf_counter()-start
        np.savez_compressed(folder/"pred.npz",index=idx,role=role,p=p,
                            **({"profile":shape} if shape is not None else {}))
        for row in flatten(stats):
            results.append(dict(panel=j,method=name,task=task,seed=seed,params=n,seconds=t,**row))
        print(task,j,name,round(t,1),flush=True)
    save(out,results,source=base["scores_sha256"],folds=fm["scores_sha256"],epochs=20,torch=torch.__version__,
         architecture="LegNet" if task=="mpra" else "BPNet",module=LEG if task=="mpra" else BP)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=["mpra","chip","atac"],required=True)
    for key in ("root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
