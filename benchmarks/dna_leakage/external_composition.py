"""Can simple composition explain the frozen PH probe? Exploratory, one allocation."""
import argparse
from pathlib import Path
import numpy as np
from external_fit import dataset,design,fit,COHORT,EXTERNAL
from frozen_tissue import source_order
from zsv import save


def residual(x,c,tr):
    """Partial out linear GC and CpG variation with source training records only."""
    z=np.column_stack([np.ones(len(c)),c])
    beta=np.linalg.lstsq(z[tr],x[tr],rcond=None)[0]
    return x-z@beta


def pad(x):
    if x.ndim!=2 or not 1<=x.shape[1]<=256:
        raise ValueError("Invalid feature count")
    return np.pad(x,((0,0),(0,256-x.shape[1])))


def run(root,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows,g,x,y=dataset(root,"tissue_mlp")
    assert x.shape==(len(rows),261)
    c=x[:,:2]
    base=dict(gc=pad(c[:,:1]),gc_cpg=pad(c),k4=x[:,5:])
    enc={}
    for m in ("cad","cad_random"):
        r,_,z,t=dataset(root,m)
        assert r==rows and z.shape==(len(rows),256)
        np.testing.assert_array_equal(y,t)
        enc[m]=z
    out.mkdir()
    records=[]
    for sp,groups in g.items():
        for arm,tr in source_order(groups,155400):
            if arm=="naive":
                continue
            q=design(rows,groups,sp,tr)
            corrected={m+"_adjusted":residual(z,c,tr) for m,z in enc.items()}
            for model,features in (base|enc|corrected).items():
                for seed in range(15520,15525):
                    dest=out/f"{sp}_{arm}_{model}_{seed}"
                    for rec in fit(features,y,q,"shared",seed,False,dest):
                        records.append(dict(source=sp,method=arm,model=model,network=seed,**rec))
            print(sp,arm,len(records),flush=True)
    save(out,records,external=EXTERNAL,cohort=COHORT,allocation=155400,
         note="Five supervised seeds on one encoder snapshot each. Linear residuals fit on source train only.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
