"""Separate changes in domain, sample and residual retrieval on fixed synthetic queries."""
import argparse
from pathlib import Path
import numpy as np

from intervention import verified
from new_domain import N,Q,design
from zsv import save


def pieces(z,v,plain_z,plain_v,source_z):
    parts=dict(external_memory=z-plain_z,domain=plain_z-source_z,
               sample=source_z-plain_v,val_memory=plain_v-v)
    if not np.isclose(sum(parts.values()),z-v,rtol=0,atol=1e-10):
        raise ValueError("Non-additive decomposition")
    return parts


def audit(source,out):
    base,records=verified(source)
    scores=[]
    for seed in range(14830,14850):
        rows=[r for r in records if r["panel"]==str(seed) and r["status"]=="ok"]
        with np.load(source/str(seed)/"world.npz") as f:
            pred,x,mu,h,e=(f[k] for k in ("predictions","x","mean","h","noise"))
            tr={r["method"]:f[r["method"]] for r in rows if r["method"] in f.files}
        if pred.shape!=(len(rows),3*Q) or not rows:
            raise ValueError("Missing world")
        feat=design(x)
        val,test,zsv=(np.arange(N+(2+i)*Q,N+(3+i)*Q) for i in range(3))
        queries=np.r_[val,test,zsv]
        ref={}
        for p,r in zip(pred,rows):
            key=tuple(r[k] for k in ("method","sampling","support","effect"))
            y=mu+float(r["effect"])*h+e
            v,t,z=np.square(p-y[queries]).reshape(3,Q).mean(1)
            np.testing.assert_allclose([v,t,z,z-v],[float(r[k]) for k in ("val","test","zsv","gap")],
                                       rtol=0,atol=1e-10)
            if int(r["memory"])==0:
                ids=tr[r["method"]]
                b=np.linalg.lstsq(feat[ids],y[ids],rcond=None)[0]
                source_y=y[zsv]+1.3*feat[zsv,1]
                source_z=np.mean((source_y-feat[zsv]@b)**2)
                ref[key]=(z,v,source_z,t)
            else:
                z0,v0,s0,t0=ref.pop(key)
                scores.append(dict(panel=seed,method=key[0],sampling=key[1],support=key[2],
                                   effect=key[3],zsv=z,gap=z-v,test_gap=z-t,source_z=s0,
                                   test_memory=t0-t,**pieces(z,v,z0,v0,s0)))
        if ref:
            raise ValueError("Missing paired predictor")
    out.mkdir()
    save(out,scores,source=base["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        p.add_argument("--"+key,type=Path,required=True)
    audit(**vars(p.parse_args()))
