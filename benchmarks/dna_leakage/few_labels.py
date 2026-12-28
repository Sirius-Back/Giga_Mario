"""Cross-context calibration with fixed predictors, target labels only in common training."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np

from intervention import verified
from unique_loci import RC
from zsv import save

LIBRARIES={
    "HepG2":"259919fcdbacff545c3effe45ee0a62491f4f9d08de6dc451f6c6772bd1763a4",
    "WTC11":"e0a06a53e0771cbd46d14da245d157ae7175e2fd0dd041badc3dec9eb3a76aca",
}
ALTERNATE={"chip":"chip","atac":"atac_alt"}


def key(s):
    return min(s,s.translate(RC)[::-1])


def target(path,digest,rows):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("Library digest")
    values={}
    with path.open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["rev"]!="0":
                continue
            k=key(r["seq"][15:-15].upper())
            v=float(r["mean_value"])
            if not np.isfinite(v) or values.setdefault(k,v)!=v:
                raise ValueError("Conflicting orientation measurements")
    return np.array([values.get(key(r["dna"]),np.nan) for r in rows])


def calibrate(p,y,support):
    if not len(support):
        return p.copy()
    # Penalty shrinks the residual slope towards zero. Offset unpenalized.
    a,b=p[support],y[support]-p[support]
    da=a-a.mean()
    slope=da@(b-b.mean())/(da@da+4.)
    return p+b.mean()+slope*(p-a.mean())


def panels(root,task,j):
    pred={}
    for m in ("random","hf_w7_t25","hf_w5_t20","union"):
        with np.load(root/task/f"{j}_{m}/pred.npz") as f:
            if not pred:
                idx=f["index"]
                z=f["role"]=="zsv"
            np.testing.assert_array_equal(idx,f["index"])
            np.testing.assert_array_equal(z,f["role"]=="zsv")
            pred[m]=(f["p"],f["role"])
    return idx,pred


def trial(y,pred,seed):
    pool=np.flatnonzero(np.isfinite(y)&np.logical_and.reduce([r=="train" for p,r in pred.values()]))
    rng=np.random.default_rng(seed)
    for rep in range(20):
        order=rng.permutation(pool)
        for n in (0,4,16):
            if (not n and rep) or n>len(pool):
                continue
            support=order[:n]
            for m,(p,role) in pred.items():
                scores={}
                fitted=calibrate(p,y,support)
                for k in ("val","test","zsv"):
                    q=(role==k)&np.isfinite(y)
                    scores[k+"_n"]=int(q.sum())
                    scores[k]=float(np.square(fitted[q]-y[q]).mean()) if q.any() else ""
                if not scores["zsv_n"]:
                    raise ValueError("Empty evaluation")
                gap=scores["zsv"]-scores["val"] if scores["val_n"] else ""
                z=(role=="zsv")&np.isfinite(y)
                null=float(np.square(y[z]-y[support].mean()).mean()) if n else ""
                yield dict(method=m,rep=rep,support=n,pool=len(pool),gap=gap,null=null,**scores)


def run(root,out):
    base,rows=verified(root/"assays")
    audit,verified_rows=verified(root/"replay")
    if len(verified_rows)!=100 or "survey" not in base:
        raise ValueError("Require complete unique-locus primary replay")
    for r in verified_rows:
        path=root/r["task"]/(r["panel"]+"_"+r["method"])/"pred.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r["predictions"]:
            raise ValueError("Changed predictions")
    results=[]
    for i,context in enumerate([*LIBRARIES,*ALTERNATE]):
        if context in LIBRARIES:
            path=root/f"input/legnet/datasets/original/{context}_averaged.tsv"
            y=target(path,LIBRARIES[context],rows)
            task="mpra"
        else:
            task=context
            path=root/"assays/profiles.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest()!=base["profiles"]:
                raise ValueError("Profiles")
            with np.load(path) as f:
                y=np.log1p(f[ALTERNATE[task]].astype(float).mean(1))
        for j in range(5):
            idx,pred=panels(root,task,j)
            for rec in trial(y[idx],pred,[1497,i,j]):
                results.append(dict(task=task,target=context,panel=j,**rec))
    out.mkdir()
    save(out,results,libraries=LIBRARIES,source=base["scores_sha256"],replay=audit["scores_sha256"],seed=1497)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for argument in ("root","out"):
        p.add_argument("--"+argument,type=Path,required=True)
    run(**vars(p.parse_args()))
