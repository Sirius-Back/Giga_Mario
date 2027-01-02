"""Conditional paired head sensitivity on a single locked encoder allocation."""
import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from external_boot import labels,resample,multiplier
from external_fit import MODELS,MODES,dataset,design,fit
from external_heads import compare
from frozen_tissue import COHORT,EXTERNAL,source_order
from tissue_data import ASSAYS
from zsv import save

DRAWS=199
ORDER=155400


def paired(block,draw):
    out=[]
    for a in ASSAYS:
        for other in ("naive","hf_w7_t25"):
            q=[block[a,m,h] for h in (a,"shared") for m in (other,"family")]
            if {r["seed"] for r in q}!={156800+draw} or {r["draw"] for r in q}!={draw}:
                raise ValueError("Unpaired initialization")
            out.append(dict(draw=draw,source=q[0]["source"],assay=a,reference=other,**compare(*q)))
    return out


def draw(i):
    groups,rows,x,y,fam,model=STATE
    w=multiplier(fam,i)
    seed=156800+i
    records=[]
    effects=[]
    with TemporaryDirectory(prefix="dna_boot_") as folder:
        for sp,g in groups.items():
            block={}
            for arm,tr in source_order(g,ORDER):
                q=resample(design(rows,g,sp,tr),w)
                for mode in MODES:
                    path=Path(folder)/f"{sp}_{mode}_{arm}"
                    for rec in fit(x,y,q,mode,seed,model=="tissue_mlp",path,boot=True):
                        item=dict(draw=i,source=sp,seed=seed,method=arm,mode=mode,**rec)
                        block[rec["assay"],arm,mode]=item
                        records.append(item)
            effects.extend(paired(block,i))
    if len(records)!=24 or len(effects)!=8:
        raise ValueError("Incomplete design")
    return records,effects


def run(root,model,out,workers):
    import torch
    global STATE
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,groups,x,y=dataset(root,model)
    STATE=groups,rows,x,y,labels(rows),model
    out.mkdir()
    records=[]
    contrasts=[]
    with get_context("fork").Pool(workers) as pool:
        for i,(scores,effects) in enumerate(pool.imap(draw,range(DRAWS))):
            records.extend(scores)
            contrasts.extend(effects)
            if i%10==0:
                print(i,len(contrasts),flush=True)
    (out/"fits").mkdir()
    info=dict(model=model,order=ORDER,cohort=COHORT,external=EXTERNAL,draws=DRAWS)
    save(out/"fits",records,**info)
    save(out,contrasts,**info)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
