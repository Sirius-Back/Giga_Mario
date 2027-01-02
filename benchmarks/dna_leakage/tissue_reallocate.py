"""Vary only source membership order at the matched 7/25 budget."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from tissue_fit import inputs
from tissue_groups import DIRECTIONS
from tissue_pool import COHORT,kin
from tissue_population import cohorts,evaluate
from tissue_select import path_predictions
from zsv import save

ARMS=("family","hf_w7_t25")
SEEDS=range(155400,155420)


def sample(g,seed,n):
    order=np.random.default_rng(seed).permutation(g["pool"])
    for arm in ARMS:
        valid=set(g[arm])
        tr=[int(i) for i in order if i in valid][:n]
        if len(set(tr))!=n:
            raise ValueError("Insufficient unique sources")
        yield arm,tr


def run(root,groups,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    panels=[inputs(root,j) for j in range(5)]
    if any(v[0]["scores_sha256"]!=COHORT for v in panels):
        raise ValueError("Feature mismatch")
    rows=sum((v[1] for v in panels),[])
    x,y=[np.concatenate([v[k] for v in panels]) for k in (2,3)]
    meta,_=verified(groups/"population")
    if meta["cohort"]!=COHORT or meta["reduced"]!=550:
        raise ValueError("Pooled budget")
    out.mkdir()
    results=[]
    for sp in DIRECTIONS:
        parent,alloc=verified(groups/sp)
        if parent["cohort"]!=COHORT:
            raise ValueError("Pool mismatch")
        with np.load(groups/sp/"pools.npz") as f:
            g=dict(f)
        for r in alloc:
            if len(g[r["method"]])!=int(r["available"]):
                raise ValueError("Eligibility")
        for seed in SEEDS:
            for m,tr in sample(g,seed,550):
                q=cohorts(rows,sp,g,tr)
                counts={k+"_kin":kin(rows,q,tr,k) for k in ("val","test","zsv","support")}
                if counts["zsv_kin"] or counts["support_kin"] or (m=="family" and any(counts.values())):
                    raise ValueError("Exposure")
                hist=path_predictions(x,y,tr,"shared",15520)
                chosen={}
                for rec in evaluate(hist,y,q):
                    if rec["stage"]=="selected":
                        chosen[rec["assay"]]=hist[rec["epoch"]-1]
                    results.append(dict(source=sp,method=m,allocation=seed,network=15520,**counts,**rec))
                np.savez_compressed(out/f"{sp}_{seed}_{m}.npz",train=tr,**chosen)
            print(sp,seed,len(results),flush=True)
    save(out,results,cohort=COHORT,budget=550,selection="source_val",torch=torch.__version__,
         source_seeds=list(SEEDS),network=15520)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","groups","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
