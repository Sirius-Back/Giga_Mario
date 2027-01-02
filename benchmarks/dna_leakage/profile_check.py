"""Independently verify per-profile divergence against mean and uniform predictions."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import jensenshannon

from intervention import verified
from zsv import save


def divergence(y,p):
    # scipy reports the distance, i.e. the square root of the divergence.
    return jensenshannon(y,p,axis=1)**2


def run(root,out):
    info,checks=verified(root/"replay")
    results=[]
    for task,keys in (("chip",("chip_alt","chip")),("atac",("atac","atac_alt"))):
        meta,records=verified(root/task)
        if meta["scores_sha256"]!=info["sources"][task]:
            raise ValueError("Invalid input scores")
        with np.load(root/"assays/profiles.npz") as f:
            signal=[f[k].astype(float) for k in keys]
        for r in records:
            name=r["panel"]+"_"+r["method"]
            with np.load(root/task/name/"pred.npz") as f:
                idx,role,p=f["index"],f["role"],f["profile"]
            ref=signal[0][idx]
            train=ref[(role=="train")&(ref.sum(1)>0)]
            baseline=(train/train.sum(1,keepdims=True)).mean(0,keepdims=True)
            y=signal[int(r["assay"]=="alternate")][idx]
            for part in ("train","val","test","zsv"):
                ok=(role==part)&(y.sum(1)>0)
                data=y[ok]
                nn=divergence(data,p[ok])
                mu=divergence(data,baseline)
                uniform=divergence(data,np.ones((1,100)))
                np.testing.assert_allclose([nn.mean(),mu.mean()],
                    [float(r[part+"_js"]),float(r[part+"_null_js"])],atol=1e-7,rtol=0)
                results.append(dict(task=task,method=r["method"],panel=r["panel"],assay=r["assay"],
                    role=part,n=len(nn),model=nn.mean(),baseline=mu.mean(),uniform=uniform.mean(),
                    better=int(nn.mean()<mu.mean()),better_uniform=int(nn.mean()<uniform.mean())))
    out.mkdir()
    save(out,results,source=info["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
