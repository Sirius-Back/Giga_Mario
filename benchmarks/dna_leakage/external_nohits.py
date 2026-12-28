"""Rescore the frozen MLP predictions after removing all families with a local hit."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from intervention import verified
from external_fit import dataset,report
from external_boot import scores_by_family,deltas,labels
from frozen_tissue import COHORT,EXTERNAL
from tissue_groups import DIRECTIONS
from tissue_fit import select
from tissue_data import ASSAYS
from zsv import save


def exclude(ext,lines):
    hit={int(line.split()[0][1:]) for line in lines}
    if not hit<=set(range(len(ext))):
        raise ValueError("Invalid hit ID")
    return {ext[i]["block"] for i in hit}


def run(root,out):
    base,results=verified(root/"tissue_mlp")
    align,_=verified(root/"similarity")
    hits=root/"similarity"/"hits.tsv"
    if (hashlib.sha256(hits.read_bytes()).hexdigest()!=align["hits_sha256"]
            or align["external"]!=EXTERNAL or base["external"]!=EXTERNAL):
        raise ValueError("Unverified inputs")
    rows,groups,x,y=dataset(root,"tissue_mlp")
    forbidden=exclude(rows[8500:],hits.read_text().splitlines())
    group=labels(rows)
    records=[]
    for sp in DIRECTIONS:
        for a in ASSAYS:
            data=scores_by_family(root,sp,a,rows,y)
            mask=np.asarray([rows[i]["block"] not in forbidden for i in data["zsv"]])
            for m in ("family","hf_w7_t25"):
                data[m]["zsv"]=data[m]["zsv"][mask]
            data["zsv"]=data["zsv"][mask]
            rng=np.random.default_rng([1558,10000])
            estimates=[]
            for j in range(40):
                w=rng.poisson(1,size=(250,int(group.max())+1))
                estimates.extend(deltas(data,{k:w[:,group[data[k]]] for k in ("zsv","val","test")}))
            bounds=np.percentile(estimates,[2.5,97.5],axis=0)
            for m in ("family","hf_w7_t25","naive","family_gc"):
                for seed in range(155400,155420):
                    with np.load(root/"tissue_mlp"/f"{sp}_{seed}_{m}_shared"/"predictions.npz") as f:
                        q={k:f[k] for k in ("train","source_val","val","test","zsv")}
                        idx=f["ids"]
                        obs=y[idx][:,select(a)]
                        q["zsv"]=q["zsv"][mask]
                        np.testing.assert_array_equal(idx[q["zsv"]],data["zsv"])
                        rec=report(obs,f[a+"_selected"].astype(float),obs[q["train"]].mean(0),q)
                        records.append(dict(source=sp,assay=a,n=len(data["zsv"]),method=m,allocation=seed,
                                            z_lo=bounds[0,0],z_hi=bounds[1,0],abs_lo=bounds[0,1],abs_hi=bounds[1,1],**rec))
    out.mkdir()
    save(out,records,cohort=COHORT,external=EXTERNAL,excluded=len(forbidden),alignment=align["hits_sha256"],
         intervals="7/25 minus family only",bootstraps=10000)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
