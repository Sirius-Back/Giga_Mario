"""Matched per-assay and joint predictors for the quantitative transfer benchmark."""
import copy
import csv
import hashlib
from pathlib import Path

import numpy as np

from external_fit import ROLES
from k562_train import BP
from profile_panel import CHANNELS
from quantitative_metrics import score,select_epoch
from tissue_fit import select, MODES

EPOCHS=20
BATCH=55
ARCHS=("bpnet_lite","gc_cpg")


def binned(logits):
    """Sum probability mass over ten adjacent positions within each strand."""
    import torch
    if tuple(logits.shape[1:])!=(16,300):
        raise ValueError("Expected 8 tracks with 2 strand channels each")
    x=logits.reshape(len(logits),8,2,30,10)
    return torch.logsumexp(x,dim=-1).transpose(-1,-2).reshape(len(x),8,60)


def build(arch):
    import torch
    from torch import nn
    if arch=="gc_cpg":
        class Composition(nn.Module):
            def __init__(self):
                super().__init__()
                self.model=nn.Sequential(nn.Linear(2,32),nn.ReLU(),nn.Linear(32,8*61))

            def forward(self,x):
                t=self.model(x).reshape(len(x),8,61)
                return t[:,:,0],t[:,:,1:]
        return Composition()
    if arch!="bpnet_lite":
        raise ValueError("Unsupported architecture")
    from bpnetlite import bpnet
    if hashlib.sha256(Path(bpnet.__file__).read_bytes()).hexdigest()!=BP:
        raise ValueError("Unregistered BPNet-lite source")

    class MultiTrack(bpnet.BPNet):
        """Keep the upstream layers and expand the scalar count layer to eight outputs."""
        def __init__(self):
            super().__init__(n_filters=32,n_layers=4,n_outputs=16,n_control_tracks=0,trimming=0)
            self.linear=nn.Linear(32,8)

        def forward(self,x):
            h=self.irelu(self.iconv(x))
            for conv,relu in zip(self.rconvs,self.rrelus):
                h=h+relu(conv(h))
            return self.linear(torch.mean(h,dim=2)),binned(self.fconv(h))
    return MultiTrack()


def inputs(sequences,train,arch):
    if any(len(s)!=300 or set(s)-set("ACGT") for s in sequences):
        raise ValueError("All inputs must have 300 resolved bases")
    if arch=="gc_cpg":
        x=np.array([[(s.count("C")+s.count("G"))/300,s.count("CG")/299] for s in sequences])
        center=x[train].mean(0)
        sd=x[train].std(0)
        scale=np.where(sd>1e-8,sd,1.)
        return ((x-center)/scale).astype("f"),center,scale
    if arch!="bpnet_lite":
        raise ValueError("Unknown representation")
    alphabet=np.frombuffer(b"ACGT",dtype=np.uint8)
    bases=np.frombuffer("".join(sequences).encode("ascii"),dtype=np.uint8).reshape(len(sequences),300)
    x=(bases[:,None,:]==alphabet[None,:,None]).astype("f")
    return x,np.zeros(0),np.ones(0)


def prepare(level,ends,tr):
    y=level[tr]
    center=y.mean(0)
    sd=y.std(0)
    scale=np.where(sd>1e-8,sd,1.)
    freq=(ends[tr]>0).mean(0)
    return center,scale,np.where(freq>0,freq,1.)


def objective(output,y,p,coverage,cols):
    import torch
    a,b=output
    level=(a[:,cols]-y).square().mean()
    # Empty profiles have exactly zero mass. Weight by train-only prevalence.
    ce=-(p*torch.log_softmax(b[:,cols],dim=-1)).sum(-1)
    return level+(ce/coverage).mean()


def infer(model,x,cols,center,scale):
    import torch
    model.eval()
    with torch.inference_mode():
        levels,shapes=[],[]
        for start in range(0,len(x),128):
            a,b=model(x[start:start+128])
            levels.append(a[:,cols].cpu().numpy().astype(float))
            shapes.append(torch.softmax(b[:,cols],-1).cpu().numpy())
    return np.concatenate(levels)*scale+center,np.concatenate(shapes)


def membership(q,n):
    if set(q)!=set(ROLES):
        raise ValueError("Wrong set of roles")
    for v in q.values():
        idx=np.asarray(v)
        if idx.dtype.kind not in "iu" or idx.ndim!=1 or not len(idx) or idx.min()<0 or idx.max()>=n:
            raise ValueError("Invalid record index")
    ids=np.unique(np.concatenate(list(q.values())))
    if sum(len(set(v)) for v in q.values())!=len(ids):
        raise ValueError("Record crosses roles")
    return ids,{k:np.searchsorted(ids,q[k]) for k in ROLES}


def fit(sequences,targets,q,mode,arch,seed,out,*,epochs=EPOCHS,batch=BATCH,initial_seed=None):
    """Caller verifies graph-level eligibility. Only source validation losses determine saved epochs."""
    import torch
    if mode not in MODES or arch not in ARCHS or out.exists() or epochs<1 or batch<1:
        raise ValueError("Invalid fit specification")
    ids,local=membership(q,len(sequences))
    tr=local["train"]
    cols=select(mode)
    level,profile,ends=(np.asarray(a)[ids][:,cols] for a in targets)
    if level.shape!=(len(ids),len(cols)) or ends.shape!=level.shape or profile.shape!=(*level.shape,60):
        raise ValueError("Wrong response dimensions")
    x,x_mu,x_sd=inputs([sequences[i] for i in ids],tr,arch)
    center,scale,coverage=prepare(level,ends,tr)
    x=torch.from_numpy(x)
    y=torch.tensor((level[tr]-center)/scale,dtype=torch.float32)
    p=torch.tensor(profile[tr],dtype=torch.float32)
    cover=torch.tensor(coverage,dtype=torch.float32)
    initial_seed=seed if initial_seed is None else initial_seed
    torch.manual_seed(initial_seed)
    model=build(arch)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng([seed,1548])
    traces=[]
    chosen={}
    predictions={}
    states={}
    best={}
    batch_digest=hashlib.sha256()
    for epoch in range(1,epochs+1):
        model.train()
        order=rng.permutation(len(tr))
        batch_digest.update(order.astype("<i8").tobytes())
        for start in range(0,len(order),batch):
            j=order[start:start+batch]
            optimizer.zero_grad(set_to_none=True)
            loss=objective(model(x[tr[j]]),y[j],p[j],cover,cols)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite source training loss")
            loss.backward()
            optimizer.step()
        a,b=infer(model,x,cols,center,scale)
        for k,col in enumerate(cols):
            scores=score(level[:,k],profile[:,k],ends[:,k],a[:,k],b[:,k],local)
            for endpoint,stats,forecast in zip(("level","shape"),scores,(a[:,k],b[:,k])):
                key=CHANNELS[col]+"_"+endpoint
                traces.append(dict(epoch=epoch,channel=CHANNELS[col],endpoint=endpoint,**stats))
                value=stats["source_val"]
                if np.isfinite(value) and value<best.get(key,np.inf):
                    chosen[key]=epoch
                    predictions[key+"_selected"]=forecast.copy()
                    best[key]=value
                if epoch==epochs:
                    predictions[key+"_last"]=forecast.copy()
        states={e:s for e,s in states.items() if e in chosen.values()}
        if epoch in chosen.values() or epoch==epochs:
            states[epoch]=copy.deepcopy(model.state_dict())
    for col in cols:
        for endpoint in ("level","shape"):
            key=CHANNELS[col]+"_"+endpoint
            trace=[r["source_val"] for r in traces if r["channel"]==CHANNELS[col] and r["endpoint"]==endpoint]
            if select_epoch(trace)!=chosen.get(key):
                raise ValueError("Epoch mismatch")
    out.mkdir(parents=True)
    with (out/"history.tsv").open("x",newline="") as f:
        keys=list(dict.fromkeys(k for r in traces for k in r))
        w=csv.DictWriter(f,fieldnames=keys,delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(traces)
    np.savez_compressed(out/"predictions.npz",ids=ids,**local,**predictions)
    torch.save(dict(states=states,chosen=chosen,epochs=epochs,batch=batch,arch=arch,mode=mode,seed=seed,
                    initial_seed=initial_seed,train_order=batch_digest.hexdigest(),x_mu=torch.tensor(x_mu),x_sd=torch.tensor(x_sd),
                    center=torch.tensor(center),scale=torch.tensor(scale),coverage=torch.tensor(coverage),
                    parameters=sum(v.numel() for v in model.parameters())),out/"states.pt")
    return traces,chosen
