"""Reassign source training priorities for a retrospective liver ATAC control."""
import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np

from external_fit import fit, ROLES
from intergenic_repeats import write
from quantitative_grid import locked
from refit_ledger import require
from rotation_filters import candidates
from rotation_heads import load_features,FEATURES
from rotation_mlp import plans,metrics,SEEDS
from tissue_data import TISSUES
from tissue_rebuild import validate
from zsv import save

ARMS=("hf_w7_t25","family")
DRAWS=range(20)


def priority(pools,draw):
    """One random ranking of the union, restricted to each eligible list."""
    require(draw in DRAWS,"Unregistered training draw")
    ids=sorted({i for v in pools.values() for i in v})
    order=np.random.default_rng([169701,draw]).permutation(ids)
    out={}
    for k,v in pools.items():
        keep=set(v)
        require(len(keep)==len(v) and len(keep)>=550,"Insufficient training records")
        out[k]=np.array([i for i in order if i in keep][:550])
    return out


def eligible(grid,visible):
    pools,roles={},{}
    for sp,t,arm,q,_ in grid:
        if sp!="mouse" or arm not in ARMS:
            continue
        rows=[r for r in visible if r["source"]==sp and int(r["rotation"])==t]
        groups={int(r["index"]):r[arm] for r in rows}
        ordinary=set(q["val"])|set(q["test"])
        pool=set(groups)-ordinary
        pools[t,arm]=candidates(pool,q,groups)
        require(set(q["train"])<=set(pools[t,arm]),"Original priority mismatch")
        if t in roles:
            for k in ROLES[1:]:
                np.testing.assert_array_equal(q[k],roles[t][k])
        roles[t]={k:q[k] for k in ROLES[1:]}
    require(len(pools)==6 and len({frozenset(pools[t,"family"]) for t in roles})==1,
            "Family candidate drift")
    return pools,roles


def fit_stops(x,y,q,seed):
    # The bootstrap shortcut in external_fit omits the final epoch.
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/"fit"
        records=list(fit(x,y,q,"atac",seed,False,d,boot=False))
        with np.load(d/"predictions.npz",allow_pickle=False) as pack:
            data=dict(pack)
    require(len(records)==2 and {r["stage"] for r in records}=={"selected","last"}
            and all(r["assay"]=="atac" and "atac_"+r["stage"] in data for r in records),
            "Expected selected and last ATAC predictions for each fit")
    return records,data


def run(root,mapping,baseline,history,rotation,filters,out):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cohort=locked(root,mapping,baseline/"heads_nt_random")
    grid,receipt=plans(cohort,history,rotation,filters)
    rows,ids,x,y=load_features(root,baseline,"gc_cpg")
    require(rows==cohort[0],"Different panels")
    with (filters/"visible.tsv").open() as f:
        pools,roles=eligible(grid,list(csv.DictReader(f,delimiter="\t")))
    out.mkdir()
    observations,assignments,arrays=[],[],{}
    for draw in DRAWS:
        print(draw,flush=True)
        cache={}
        for (t,arm),tr in sorted(priority(pools,draw).items()):
            q=dict(train=tr,**roles[t])
            kin=validate(cohort[2],q,arm)
            active=np.unique(np.concatenate(list(q.values())))
            require(np.isin(active,ids).all(),"Missing active input")
            local={k:np.searchsorted(active,v) for k,v in q.items()}
            assignments.extend(dict(draw=draw,rotation=t,method=arm,position=j,index=i)
                               for j,i in enumerate(tr))
            for seed in SEEDS:
                key=arm,seed,tuple(tr)
                if key not in cache:
                    cache[key]=fit_stops(x,y,q,seed)
                records,data=cache[key]
                np.testing.assert_array_equal(active,data["ids"])
                for k in ("train","source_val"):
                    np.testing.assert_array_equal(local[k],data[k])
                for r in records:
                    stage=r["stage"]
                    p=data["atac_"+stage][:,TISSUES.index("liver")].astype(float)
                    tag=f"d{draw}_r{t}_{arm}_{seed}_{stage}"
                    for k in ("val","test","zsv"):
                        arrays[tag+"_"+k]=p[local[k]]
                    values=metrics(y[active,TISSUES.index("liver")],p,local)
                    observations.append(dict(draw=draw,rotation=t,method=arm,seed=seed,stage=stage,
                                             epoch=r["epoch"],**kin,**values))
    require(len(observations)==480 and len(arrays)==1440,"Incomplete controls")
    from profile_panel import sha
    np.savez_compressed(out/"targets.npz",**arrays)
    save(out,observations,filters=receipt,features=FEATURES["gc_cpg"],seeds=SEEDS,torch=str(torch.__version__),
         train=write(out/"train.tsv",assignments),predictions=sha(out/"targets.npz"),
         note="Retrospective mouse-to-human ATAC liver sensitivity. Same initial states and target roles.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","baseline","history","rotation","filters","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
