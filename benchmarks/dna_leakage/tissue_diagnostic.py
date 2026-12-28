"""Separate discrimination, prevalence and prediction bias before adaptation."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from tissue_data import ASSAYS,TISSUES
from tissue_fit import inputs,sets
from tissue_groups import DIRECTIONS
from zsv import save


def auc(obs,p):
    pos=p[obs==1]
    neg=p[obs==0]
    if not len(pos) or not len(neg):
        return ""
    delta=pos[:,None]-neg
    return float((delta>0).mean()+.5*(delta==0).mean())


def diagnostic(obs,p,mu):
    rate=obs.mean()
    err=((p-obs)**2).mean()
    bias=(p.mean()-rate)**2
    shape=p.var()-2*((p-p.mean())*(obs-rate)).mean()
    np.testing.assert_allclose(err,rate*(1-rate)+bias+shape,atol=1e-12,rtol=0)
    return dict(n=len(obs),rate=rate,pred=p.mean(),auc=auc(obs,p),brier=err,
                null=((mu-obs)**2).mean(),bias2=bias,shape=shape)


def run(root,out):
    results=[]
    for j in range(5):
        meta,rows,x,y=inputs(root,j)
        for arm in ("naive","family"):
            path=root/f"groups/{j}/{arm}"
            if verified(root/arm)[0]["cohort"]!=meta["scores_sha256"]:
                raise ValueError("Membership")
            for sp in DIRECTIONS:
                with np.load(path/"training.npz") as f:
                    q=sets(rows,sp,f[sp])
                for mode in (*ASSAYS,"shared"):
                    pred=np.load(root/arm/f"{j}_{sp}_{mode}/matched.npy")
                    for i,a in enumerate(ASSAYS):
                        if mode not in (a,"shared"):
                            continue
                        for h,t in enumerate(TISSUES):
                            col=i*4+h
                            mu=y[q["train"],col].mean()
                            for cohort,ids in q.items():
                                stats=diagnostic(y[ids,col],pred[ids,col],mu)
                                results.append(dict(panel=j,method=arm,source=sp,mode=mode,assay=a,
                                                    tissue=t,cohort=cohort,**stats))
    out.mkdir()
    save(out,results,cohort=meta["scores_sha256"],stage="matched")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
