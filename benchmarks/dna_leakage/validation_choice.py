"""Cross-fit validation tuning of an unthresholded nearest-neighbour residual."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from new_domain import N,Q,design
from zsv import save


def weight(x,y):
    norm=x@x
    return float(np.clip(x@y/norm,0.,1.)) if norm else 0.


def run(source,out,seeds=range(14830,14850)):
    base,records=verified(source)
    rows=[]
    out.mkdir()
    for seed in seeds:
        with np.load(source/str(seed)/"world.npz") as f:
            a={k:f[k] for k in f.files if k!="predictions"}
        x=a["x"]
        feat=design(x)
        val,test,z=(np.arange(N+(2+i)*Q,N+(3+i)*Q) for i in range(3))
        queries=np.r_[val,test,z]
        rep=np.eye(4,dtype=np.float32)[x[:,4:]].reshape(len(x),-1)
        sim=rep[queries]@rep[:N+2*Q].T
        halves=np.split(np.random.default_rng([1504,seed]).permutation(Q),2)
        for r in records:
            if (r["panel"]!=str(seed) or r["status"]!="ok" or r["memory"]!="0"
                or r["sampling"]!="uniform" or r["support"]!="64"):
                continue
            m=r["method"]
            tr=a[m]
            loc=tr[sim[:,tr].argmax(1)]
            y=a["mean"]+float(r["effect"])*a["h"]+a["noise"]
            w=np.linalg.lstsq(feat[tr],y[tr],rcond=None)[0]
            prev=feat@w
            residual=y[loc]-prev[loc]
            prev[test]=feat[test]@np.array([float(r["strong"]),float(r["weak"])])
            prev[z]=feat[z]@np.array([float(r["strong"]),float(r["weak"])])
            err=y[queries]-prev[queries]
            plain=np.square(err).reshape(3,Q).mean(1)
            np.testing.assert_allclose(plain,[float(r[k]) for k in ("val","test","zsv")],rtol=0,atol=1e-10)
            pairs=[]
            for tune,ev in (halves,halves[::-1]):
                alpha=weight(residual[tune],err[tune])
                losses=np.square(err-alpha*residual)
                train=np.mean(np.square((y[tr]-prev[tr])*(1-alpha)))
                pairs.append([alpha,train,losses[ev].mean(),losses[Q:2*Q].mean(),losses[2*Q:].mean()])
            alpha,train,v,t,ext=np.mean(pairs,axis=0)
            rows.append(dict(panel=seed,method=m,effect=r["effect"],alpha=alpha,train=train,
                             val=v,test=t,zsv=ext,gap=ext-v,test_gap=ext-t,plain_z=plain[2],
                             plain_gap=plain[2]-plain[0],null_z=float(r["null_z"]),
                             null_train=y[tr].var(),val_kin=int(r["val_kin"]),val_n=Q))
    save(out,rows,source=base["scores_sha256"],seed=1504,support=64)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
