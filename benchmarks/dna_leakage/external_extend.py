"""Append only missing pretrained embeddings for the exact MLP replacement panels."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from caduceus_cpu import cad_model
from external_fit import dataset,COHORT,EXTERNAL
from external_swap import plans
from frozen_tissue import nt_model,RC,visible
from intervention import verified
from zsv import save


def needed(rows,groups):
    gc=np.asarray([r["dna"].count("G")+r["dna"].count("C") for r in rows])
    used={j for _,_,tr in plans(rows,groups,gc) for arm in tr for j in arm}
    return np.array(sorted(used-set(visible(groups))),dtype=int)


def verify_overlap(y,z):
    if not np.isfinite(y).all() or not np.isfinite(z).all() or y.shape!=z.shape:
        raise ValueError("Invalid encoder overlap")
    np.testing.assert_allclose(y,z,atol=5e-4,rtol=5e-4)
    return float(np.max(np.abs(y-z)))


def run(root,model,out,threads):
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(1559)
    rows,g,x,_=dataset(root,model)
    controls=visible(g)[::500]
    add=needed(rows,g)
    if len(add)!=1926 or np.isfinite(x[add]).any():
        raise ValueError("Unexpected membership")
    ids=np.concatenate([controls,add])
    cad=model=="cad"
    path=root/"input"/("cad" if cad else "nt")
    out.mkdir()
    fn=cad_model(path,False,out) if cad else nt_model(path,False)
    bs=16 if cad else 32
    values=[]
    with torch.inference_mode():
        for j in range(0,len(ids),bs):
            seq=[rows[i]["dna"] for i in ids[j:j+bs]]
            rc=[s.translate(RC)[::-1] for s in seq]
            b=(fn(seq)+fn(rc))/2
            if len(b)!=len(seq) or not torch.isfinite(b).all():
                raise ValueError("Nonfinite features")
            values.append(b.numpy())
            if j%(bs*10)==0:
                print(j,len(ids),flush=True)
    rep=np.concatenate(values,axis=0)
    error=verify_overlap(x[controls],rep[:len(controls)])
    np.savez(out/"features.npz",index=add,x=rep[len(controls):])
    digest=hashlib.sha256((out/"features.npz").read_bytes()).hexdigest()
    base=verified(root/("cad_pre" if cad else "nt_pre"))[0]
    save(out,[dict(rows=len(add),sha=digest,overlap=len(controls),max_error=error)],
         model=model,cohort=COHORT,external=EXTERNAL,source=base["scores_sha256"],threads=threads)


def expanded(root,model):
    rows,g,x,y=dataset(root,model)
    dest=root/("extra_"+model)
    m,results=verified(dest)
    origin=verified(root/("cad_pre" if model=="cad" else "nt_pre"))[0]
    f=dest/"features.npz"
    if (m["cohort"]!=COHORT or m["external"]!=EXTERNAL or m["model"]!=model or
            m["source"]!=origin["scores_sha256"] or hashlib.sha256(f.read_bytes()).hexdigest()!=results[0]["sha"]):
        raise ValueError("Mismatched extension")
    with np.load(f) as a:
        np.testing.assert_array_equal(a["index"],needed(rows,g))
        x[a["index"]]=a["x"]
    return rows,g,x,y


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",choices=("nt_pre","cad"),required=True)
    p.add_argument("--threads",type=int,default=4)
    run(**vars(p.parse_args()))
