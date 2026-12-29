"""Complete the frozen pretrained and seeded random features for the source pools."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import numpy as np
from caduceus_cpu import cad_model
from external_fit import dataset,COHORT,EXTERNAL
from external_swap import plans
from frozen_tissue import nt_model,RC,visible
from intervention import verified
from zsv import save

MODELS=("nt_pre","cad","nt_random","cad_random")


def check_scan(model):
    """Fail before creating the destination, allowing a clean worker retry."""
    if not model.startswith("cad"):
        return
    directory=os.getenv("DNA_SCAN16_DIR")
    expected=os.getenv("DNA_SCAN16_SHA256")
    if directory or expected:
        if not directory or not expected:
            raise ValueError("Both DNA_SCAN16_DIR and DNA_SCAN16_SHA256 are required")
        from caduceus_cpu import digest
        if digest(Path(directory)/"scan16.json")!=expected:
            raise ValueError("Scan manifest digest mismatch")
    elif shutil.which("g++") is None:
        raise RuntimeError("Set DNA_SCAN16_DIR and DNA_SCAN16_SHA256 for this worker without g++")


def original(root,model):
    if model not in MODELS:
        raise ValueError("Unsupported frozen encoder")
    meta=verified(root/("cad_pre" if model=="cad" else model))[0]
    if meta["random"]!=model.endswith("_random") or meta["seed"]!=1559:
        raise ValueError("Mismatched initialization")
    return meta


def missing(groups):
    pool=set().union(*(set(g["pool"]) for g in groups.values()))
    return np.array(sorted(pool-set(visible(groups))),dtype=int)


def needed(rows,groups):
    gc=np.asarray([r["dna"].count("G")+r["dna"].count("C") for r in rows])
    used={j for _,_,tr in plans(rows,groups,gc) for arm in tr for j in arm}
    ids=np.array(sorted(used-set(visible(groups))),dtype=int)
    np.testing.assert_array_equal(ids,missing(groups))
    return ids


def verify_overlap(y,z):
    if not np.isfinite(y).all() or not np.isfinite(z).all() or y.shape!=z.shape:
        raise ValueError("Invalid encoder overlap")
    np.testing.assert_allclose(y,z,atol=5e-4,rtol=5e-4)
    return float(np.max(np.abs(y-z)))


def run(root,model,out,threads):
    check_scan(model)
    import torch
    torch.set_num_threads(threads)
    base=original(root,model)
    rows,g,x,_=dataset(root,model)
    controls=visible(g)[::500]
    add=needed(rows,g)
    if len(add)!=1926 or np.isfinite(x[add]).any():
        raise ValueError("Unexpected membership")
    ids=np.concatenate([controls,add])
    cad=model.startswith("cad")
    path=root/"input"/("cad" if cad else "nt")
    out.mkdir()
    torch.manual_seed(base["seed"])
    fn=cad_model(path,base["random"],out) if cad else nt_model(path,base["random"])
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
    save(out,[dict(rows=len(add),sha=digest,overlap=len(controls),max_error=error)],
         model=model,cohort=COHORT,external=EXTERNAL,source=base["scores_sha256"],threads=threads,
         random=base["random"],seed=base["seed"],batch=bs,torch=torch.__version__)


def expanded(root,model,*,extra=None):
    rows,g,x,y=dataset(root,model)
    dest=(root if extra is None else extra)/("extra_"+model)
    m,results=verified(dest)
    origin=original(root,model)
    if origin["random"] and (m.get("seed")!=origin["seed"] or m.get("random") is not True):
        raise ValueError("Random extension mismatch")
    f=dest/"features.npz"
    if (m["cohort"]!=COHORT or m["external"]!=EXTERNAL or m["model"]!=model or
            m["source"]!=origin["scores_sha256"] or hashlib.sha256(f.read_bytes()).hexdigest()!=results[0]["sha"]):
        raise ValueError("Mismatched extension")
    with np.load(f) as a:
        np.testing.assert_array_equal(a["index"],needed(rows,g))
        if np.isfinite(x[a["index"]]).any() or not np.isfinite(a["x"]).all():
            raise ValueError("Overlapping or invalid extended features")
        x[a["index"]]=a["x"]
    return rows,g,x,y


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--threads",type=int,default=4)
    run(**vars(p.parse_args()))
