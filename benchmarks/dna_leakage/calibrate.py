"""Calibrate changes in optimism on fixed queries and unseen families."""
import argparse
from pathlib import Path

import numpy as np

from controls import design,lookup,macro_f1
from zsv import integrity,metrics,save


def targets(x,family,seed):
    rng=np.random.default_rng([1465,seed,1])
    n,k=len(x),x.shape[1]
    gc=(design(x)[:,1]-k/2)/np.sqrt(k/4)
    code=rng.integers(4,size=(n,k))[family]
    mask=rng.integers(2,size=(n,k))[family]
    effect=rng.normal(size=n)[family]
    local=(x==0).astype(int)
    return dict(seq_rc=(3-x[:,::-1],4),seq_family=(code,4),site_rule=(local,2),
                site_family=(mask,2),site_mixed=(np.where(np.arange(k)%2,local,mask),2),
                expression_gc=(gc,0),expression_family=(effect,0),
                expression_mixed=((effect+gc)/np.sqrt(2),0),expression_noise=(rng.normal(size=n),0))


def draw(seed,n=256):
    rng=np.random.default_rng([1465,seed,0])
    x=rng.integers(4,size=(5*n,64))
    change=rng.random((n,64))<.1
    while not change.any(1).all():
        bad=~change.any(1)
        change[bad]=rng.random((sum(bad),64))<.1
    x[3*n:4*n]=(x[:n]+change*rng.integers(1,4,change.shape))%4
    family=np.arange(len(x))
    family[3*n:4*n]=np.arange(n)
    return x,family


def panel(seed,d,n=256):
    x,family=draw(seed,n)
    dna=["".join(np.array(list("ACGT"))[r]) for r in x]
    if len(set(dna))!=len(x):
        raise ValueError("Unexpected copies")
    truth=targets(x,family,seed)
    flat=np.eye(4)[x].reshape(len(x),-1)
    stored=dict(x=x,family=family,**{k:v for k,(v,_) in truth.items()})
    for arm,first in (("absent",n),("present",0)):
        tr=np.r_[first:first+n,2*n:3*n]
        parts=[tr,np.arange(3*n,3*n+n//2),np.arange(3*n+n//2,4*n),np.arange(4*n,5*n)]
        roles={i:k for k,q in zip(("train","val","test","zsv"),parts) for i in q}
        info=integrity({i:dna[i] for i in roles},{i:family[i] for i in roles},roles)
        if info["val_exact_rc"] or info["test_exact_rc"]:
            raise ValueError("Exact copy")
        sim=flat@flat[tr].T/64
        nn=tr[sim.argmax(1)]
        g=np.exp(8*(sim-1))
        w=np.linalg.solve(g[tr]+.01*np.eye(len(tr)),g.T).T
        stored[arm]=tr
        for task,(y,k) in truth.items():
            preds={"1nn":y[nn]}
            if k:
                z=np.eye(k)[y[tr]].reshape(len(tr),-1)
                preds["kernel"]=(w@z).reshape(len(x),64,k).argmax(2)
                u=x[:,::-1] if task.startswith("seq_") else x
                preds["lookup"]=lookup(u[tr],y[tr],u,k)
            else:
                preds["kernel"]=w@y[tr]
                preds["gc_ols"]=design(x)@np.linalg.lstsq(design(x[tr]),y[tr],rcond=None)[0]
            for m,pred in preds.items():
                scores=[macro_f1(y[q],pred[q],k) if k else np.mean((y[q]-pred[q])**2) for q in parts]
                row=dict(seed=seed,arm=arm,task=task,model=m,metric="macro_f1" if k else "mse",
                         **info,**metrics(*scores,loss=k==0),null_train="",null_z="")
                if not k:
                    row.update(null_train=np.var(y[tr]),null_z=np.mean((y[parts[-1]]-y[tr].mean())**2))
                stored[f"{arm}_{task}_{m}"]=pred
                yield row
    np.savez_compressed(d/f"{seed}.npz",**stored)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    d=p.parse_args().out
    d.mkdir(parents=True,exist_ok=False)
    save(d,[row for seed in range(14650,14670) for row in panel(seed,d)],margin=.01)
