"""Identical 512-column readouts for six archived representations on role rotations."""
import argparse
from pathlib import Path

import numpy as np

from external_extend import expanded
from external_fit import dataset, ROLES
from intervention import verified
from nt_seed_audit import active, ACTIVE, digest
from quantitative_grid import locked
from reciprocal_heads import matched, WIDTHS
from refit_ledger import require
from rotation_mlp import plans, train_grid

FEATURES={
    "gc_cpg":"deffb1def6d3d88bb549dbd1d0f55cc61ca27200cb1f2c0e4714a91f07e73cae",
    "tissue_mlp":"12c3d272fc162056f36c810306f1d4e9ca91d4e08cacd4b7435520f57f75c88b",
    "nt_pre":"6f5f3619735af9135cdacf338b84cb4839bd0dbe276b27840919e4245a0f5ceb",
    "nt_random":"a7ac73aa3c35965779f857ed7d75eb939e63b661650fe0361b91cf441260d5d4",
    "cad":"b7452620d50b77e26e45d243b9280637cfc6b8cde33697004950dfa9b1736f8e",
    "cad_random":"aa8be7469df730a5a5f3517d3aa6076af81213c615361295e6cf2290bc78e3f0",
}


def padded(x,indices,model,expected):
    z=matched(x,model)
    require(np.isfinite(z[indices]).all(),"Missing features")
    require(digest(z[indices].astype("<f8").tobytes())==expected,"Representation drift")
    return z


def load_features(root,baseline,model):
    if model in ("gc_cpg","tissue_mlp"):
        rows,pools,x,y=dataset(root,"tissue_mlp")
        x=x[:,:WIDTHS[model]]
    else:
        extra={"nt_random":baseline,"cad_random":baseline/"retry"}.get(model)
        rows,pools,x,y=expanded(root,model,extra=extra)
    ids=active(pools)
    meta,_=verified(baseline/("heads_"+model))
    require(meta["active_sha256"]==ACTIVE and meta["feature_sha256"]==FEATURES[model]
            and meta["n_features"]==WIDTHS[model] and meta["context"]==300,"Wrong feature manifest")
    return rows,ids,padded(x,ids,model,FEATURES[model]),y


def run(root,mapping,baseline,history,rotation,filters,model,out):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if out.exists():
        raise FileExistsError(out)
    cohort=locked(root,mapping,baseline/"heads_nt_random")
    grid,receipt=plans(cohort,history,rotation,filters)
    rows,ids,x,y=load_features(root,baseline,model)
    require(rows==cohort[0],"Different input roster")
    needed=np.unique(np.concatenate([q[k] for _,_,_,q,_ in grid for k in ROLES]))
    require(np.isin(needed,ids).all() and (needed<8500).all(),"Unverified input")
    train_grid(x,y,grid,out,receipt,FEATURES[model],False,representation=model,
               active=ACTIVE,context=300,width=512,epochs=50)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","baseline","history","rotation","filters","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",choices=FEATURES,required=True)
    run(**vars(p.parse_args()))
