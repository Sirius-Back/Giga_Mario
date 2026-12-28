"""Training-only regularization and development-only stopping controls."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from tissue_fit import EPOCHS,inputs,sets,net,features,scores
from tissue_groups import DIRECTIONS
from zsv import save

REGIMES={"reference":(.01,0.),"decay":(.5,0.),"dropout":(.01,.3)}


def choose(hist,q,y,selector):
    if selector=="fixed":
        return len(hist)-1
    if selector not in ("source_val","val"):
        raise ValueError("Unregistered selection set")
    idx=q[selector]
    return int(np.argmin(np.mean((hist[:,idx]-y[idx])**2,axis=(1,2))))


def trajectory(x,y,tr,seed,regime):
    import torch
    torch.manual_seed(seed)
    xx=torch.tensor(features(x,tr),dtype=torch.float32)
    yy=torch.tensor(y[tr],dtype=torch.float32)
    mu=yy.mean(0)
    sd=yy.std(0,unbiased=False)
    yy=(yy-mu)/sd
    model=net()
    wd,rate=REGIMES[regime]
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=wd)
    history=[]
    for epoch in range(1,EPOCHS+1):
        opt.zero_grad(set_to_none=True)
        a=model[1](model[0](xx[tr]))
        pred=model[2](torch.nn.functional.dropout(a,p=rate,training=True))
        loss=((pred-yy)**2).mean()
        loss.backward()
        opt.step()
        if epoch%5==0:
            with torch.no_grad():
                history.append((model(xx)*sd+mu).clamp(0,1).numpy())
    return np.stack(history)


def run(root,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    out.mkdir()
    results=[]
    for j in range(5):
        meta,rows,x,y=inputs(root,j)
        for arm in ("naive","family"):
            path=root/f"groups/{j}/{arm}"
            if verified(path)[0]["cohort"]!=meta["scores_sha256"]:
                raise ValueError("Membership")
            for k,sp in enumerate(DIRECTIONS):
                with np.load(path/"training.npz") as f:
                    q=sets(rows,sp,f[sp])
                seed=15210+2*j+k
                for regime in REGIMES:
                    hist=trajectory(x,y,q["train"],seed,regime)
                    if regime=="reference":
                        np.testing.assert_array_equal(hist[-1],np.load(root/arm/f"{j}_{sp}_shared/fixed.npy"))
                    np.save(out/f"{arm}_{j}_{sp}_{regime}.npy",hist)
                    for selection in ("fixed","source_val","val"):
                        i=choose(hist,q,y,selection)
                        for rec in scores(y,hist[i].astype(float),q,"shared"):
                            results.append(dict(panel=j,source=sp,method=arm,regime=regime,selection=selection,
                                                epoch=5*(i+1),**rec))
        print(j,len(results),flush=True)
    save(out,results,cohort=meta["scores_sha256"],regimes=REGIMES,torch=torch.__version__)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
