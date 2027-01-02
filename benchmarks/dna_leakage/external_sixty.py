"""Post hoc 7/60 comparison on the frozen family design. No new primary claim."""
import argparse
from pathlib import Path
import numpy as np
from external_fit import dataset,design,fit,select,kin,COHORT,EXTERNAL
from external_boot import labels,weighted,ASSAYS
from intervention import verified
from zsv import save

ARM="hf_w7_t60"


def pick(g,order):
    ids=set(g[ARM])
    if len(ids)<550:
        raise ValueError("Insufficient source")
    return np.array([i for i in np.random.default_rng(order).permutation(g["pool"]) if i in ids][:550])


def intervals(root,out,sp,a,y,group):
    data={}
    for path,method,key in ((root/"tissue_mlp","family","family"),(out,ARM,ARM)):
        cube={k:[] for k in ("zsv","val","test")}
        for seed in range(155400,155420):
            with np.load(path/f"{sp}_{seed}_{method}_shared"/"predictions.npz") as f:
                p=f[a+"_selected"].astype(float)
                for k,v in cube.items():
                    ids=f["ids"][f[k]]
                    np.testing.assert_array_equal(data.setdefault(k,ids),ids)
                    v.append(((p[f[k]]-y[ids][:,select(a)])**2).mean(1))
        data[key]={k:np.column_stack(v) for k,v in cube.items()}
    draws=[]
    rng=np.random.default_rng([1558,10000])
    for i in range(40):
        w=rng.poisson(1,size=(250,int(group.max())+1))
        weights={k:w[:,group[data[k]]] for k in ("zsv","val","test")}
        results=[]
        for arm in ("family",ARM):
            z,v=[weighted(data[arm][k],weights[k]) for k in ("zsv","val")]
            results.append(np.column_stack([z.mean(1),abs(z-v).mean(1)]))
        draws.extend(results[1]-results[0])
    lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
    return dict(z_lo=lo[0],z_hi=hi[0],abs_lo=lo[1],abs_hi=hi[1])


def run(root,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    m,_=verified(root/"tissue_mlp")
    if m["external"]!=EXTERNAL or m["cohort"]!=COHORT:
        raise ValueError("Wrong baseline")
    rows,groups,x,y=dataset(root,"tissue_mlp")
    records=[]
    out.mkdir()
    for sp,g in groups.items():
        subset=[]
        for order in range(155400,155420):
            tr=pick(g,order)
            q=design(rows,g,sp,tr)
            counts={k+"_kin":kin(rows,q,tr,k) for k in ("val","test","zsv")}
            if counts["zsv_kin"]:
                raise ValueError("External overlap")
            folder=out/f"{sp}_{order}_{ARM}_shared"
            for rec in fit(x,y,q,"shared",15520,True,folder):
                subset.append(dict(source=sp,method=ARM,mode="shared",allocation=order,**counts,**rec))
        ci={a:intervals(root,out,sp,a,y,labels(rows)) for a in ASSAYS}
        for rec in subset:
            records.append(dict(**rec,**(ci[rec["assay"]] if rec["stage"]=="selected"
                                         else {k:"" for k in ci[rec["assay"]]})))
    save(out,records,external=EXTERNAL,cohort=COHORT,reference=m["scores_sha256"],
         arm=ARM,bootstrap="selected only, 10000 fixed paired draws, 7/60 minus family")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
