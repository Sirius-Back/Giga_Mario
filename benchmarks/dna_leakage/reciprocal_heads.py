"""Paired single-assay and joint readouts under the expanded historical graph."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from external_extend import expanded
from external_fit import dataset, MODES
from tissue_rebuild import run_grid, ORDERS

WIDTHS={"gc_cpg":2,"tissue_mlp":261,"cad":256,"cad_random":256,"nt_pre":512,"nt_random":512}


def matched(x, model):
    if x.ndim!=2 or x.shape[1]!=WIDTHS[model] or np.isinf(x).any():
        raise ValueError("Invalid feature table")
    return np.pad(x,((0,0),(0,512-x.shape[1])))


def schedule():
    # Keep the 0.8 allocation-only reference separate from the initialization sensitivity.
    return ([(-1,i,15520) for i in ORDERS]+
            [(j,155400+int(np.random.default_rng([j,1558,1]).integers(20)),156800+j) for j in range(199)])


def run(root, mapping, extra, out, model, workers):
    if model in ("gc_cpg","tissue_mlp"):
        rows,pools,x,y=dataset(root,"tissue_mlp")
        if model=="gc_cpg":
            x=x[:,:2]
    else:
        rows,pools,x,y=expanded(root,model,extra=extra if model.endswith("_random") else None)
    if any(len(r["dna"])!=300 for r in rows):
        raise ValueError("Context length mismatch")
    x=matched(x,model)
    active=sorted({int(j) for group in pools.values() for k in ("pool","source_val","val","test","zsv")
                   for j in group[k]})
    if not np.isfinite(x[active]).all():
        raise ValueError("Missing source or evaluation vector")
    run_grid(root,mapping,out,workers,x,y,rows,pools,schedule(),model,MODES,False,
             n_features=WIDTHS[model],active=len(active),head_parameters=512*128+128+128*8+8,
             feature_sha256=hashlib.sha256(x[active].astype("<f8").tobytes()).hexdigest(),
             active_sha256=hashlib.sha256(np.asarray(active,dtype="<i8").tobytes()).hexdigest(),
             context=300,epochs=50,readout="128 ReLU, training-only scaling, AdamW 0.004",
             note="Matched supervised readouts. Per-assay source selection. Prior encoder exposure unknown.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","extra","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",choices=WIDTHS,required=True)
    p.add_argument("--workers",type=int,required=True)
    run(**vars(p.parse_args()))
