"""Can simple composition explain the frozen PH probe? Exploratory, one allocation."""
import argparse
from pathlib import Path
import numpy as np
from external_fit import dataset,design,fit,COHORT,EXTERNAL
from frozen_tissue import source_order
from zsv import save
from intervention import verified


def residual(x,c,tr):
    """Partial out linear GC and CpG variation with source training records only."""
    z=np.column_stack([np.ones(len(c)),c])
    beta=np.linalg.lstsq(z[tr],x[tr],rcond=None)[0]
    return x-z@beta


def pad(x):
    if x.ndim!=2 or not 1<=x.shape[1]<=256:
        raise ValueError("Invalid feature count")
    return np.pad(x,((0,0),(0,256-x.shape[1])))


def check_draw(meta,reference,weights,prior):
    if (meta["model"]!=reference["model"] or not meta["random"] or
        meta["seed"] in prior or not np.isfinite(weights).all()):
        raise ValueError("Invalid or repeated PH draw")
    for previous in prior.values():
        if np.array_equal(weights,previous):
            raise ValueError("Repeated PH features")


def run(root,out,extra=()):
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
    reference,_=verified(root/"cad_random")
    idx=np.isfinite(enc["cad_random"]).all(1)
    draws={reference["seed"]:enc["cad_random"][idx]}
    digests={reference["seed"]:reference["scores_sha256"]}
    for path in extra:
        meta,_=verified(path)
        _,_,z,t=dataset(root,"cad_random",snapshot=path)
        np.testing.assert_array_equal(y,t)
        check_draw(meta,reference,z[idx],draws)
        draws[meta["seed"]]=z[idx]
        digests[meta["seed"]]=meta["scores_sha256"]
        enc["cad_random_"+str(meta["seed"])]=z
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
         random_ph=digests,
         note="Five supervised seeds per encoder. Linear residuals fit on source train only.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--extra",nargs="*",type=Path,default=[])
    run(**vars(p.parse_args()))
