"""Train the existing promoter MLP from scratch on each historical rotation."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from external_fit import fit, ROLES
from intervention import verified
from profile_panel import sha
from quantitative_grid import GROUPS, locked
from refit_ledger import require
from rotation_filters import ARMS, candidates, restore, visible
from tissue_data import ASSAYS, TISSUES
from tissue_diagnostic import auc
from tissue_fit import inputs, MODES
from tissue_rebuild import validate
from zsv import save

SEEDS = (15520, 164001)
FEATURES = "7d19bb44f1db5ead4da4d2784aec4f16ef593a7cd5a2a14a8598f4b9f8fdc6fc"


def plans(cohort,history,rotation,filters):
    import csv
    digest,cells=restore(cohort,history,rotation)
    info,scores=verified(filters)
    require(digest=="96fb5c2fb266ecd5b6eceafcfe03163964a541e547ac704d9183c379b5ce3c78", "Unknown rotation")
    require(info["rotation"]==digest and info["graph"]==GROUPS and len(scores)==24, "Unlinked filtering")
    tables={}
    for name in ("train","visible"):
        path=filters/(name+".tsv")
        require(sha(path)==info[name], "Altered assignment file")
        with path.open() as f:
            tables[name]=list(csv.DictReader(f,delimiter="\t"))
    require(len(tables["train"])==24*550, "Missing training records")
    fixed={}
    blocks=cohort[2]
    output=[]
    for sp,turn,q,pool in cells:
        def cell(rows):
            return [r for r in rows if r["source"]==sp and int(r["rotation"])==turn]
        v=cell(tables["visible"])
        ids=visible(q,pool,blocks)
        require(len(v)==len(ids) and set(int(r["index"]) for r in v)==set(ids), "Invalid search space")
        for arm in ARMS:
            r,=[s for s in cell(scores) if s["method"]==arm]
            group={int(x["index"]):x[arm] for x in v}
            require(int(r["saturated"])==0 and int(r["maximum"])<int(r["limit"])==2*len(v), "Truncated search")
            if arm=="family":
                require(all(g==str(blocks[i]) for i,g in group.items()), "Wrong graph")
            allowed=candidates(pool,q,group)
            chosen=[t for t in cell(tables["train"]) if t["method"]==arm]
            require([int(t["position"]) for t in chosen]==list(range(550)), "Incomplete training order")
            train=[int(t["index"]) for t in chosen]
            require(len(allowed)==int(r["eligible"]) and allowed[:550]==train, "Wrong priority")
            if arm=="family":
                require(fixed.setdefault(sp,train)==train, "Family exclusion drift")
            assign=dict(q,train=np.array(train))
            kin=validate(blocks,assign,arm)
            require(all(n==int(r[k]) for k,n in kin.items()), "Exposure mismatch")
            output.append((sp,turn,arm,assign,kin))
    return output,info["scores_sha256"]


def grade(values):
    """No holdout metric enters the learning gate."""
    for k in ("train","source_val","val","test"):
        if not values[k]<values[k+"_null"]:
            return False
    return all(values[k+"_auc"]>.5 and values[k]<values[k+"_constant"] for k in ("val","test"))


def metrics(y,p,local):
    tr_mean=y[local["train"]].mean()
    result={}
    for role,ix in local.items():
        a,b=y[ix],p[ix]
        rank=auc(a,b)
        require(rank!="" and np.isfinite(b).all() and np.all((0<=b)&(b<=1)), "Unusable probabilities")
        result[role]=np.square(a-b).mean()
        result[role+"_null"]=np.square(a-tr_mean).mean()
        result[role+"_constant"]=np.square(a-b.mean()).mean()
        result[role+"_auc"]=rank
    result.update(skill=1-result["source_val"]/result["source_val_null"],learned=int(grade(result)))
    for k in ("val","test"):
        result[k+"_gap"]=result["zsv"]-result[k]
        result[k+"_absolute"]=abs(result[k+"_gap"])
    return result


def composition_only(x,rows):
    """Retain the same two column positions, width, scaling and seed-dependent weights."""
    require(x.shape==(len(rows),261), "Feature dimensions")
    values=np.zeros_like(x)
    for i,r in enumerate(rows):
        dna=r["dna"]
        require(len(dna)==300 and set(dna)<=set("ACGT"), "Invalid window")
        values[i,0]=(dna.count("C")+dna.count("G"))/300
        values[i,1]=dna.count("CG")/299
    np.testing.assert_array_equal(values[:,:2],x[:,:2])
    return values


def run(root,mapping,reference,history,rotation,filters,out,composition=False):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if out.exists():
        raise FileExistsError(out)
    cohort=locked(root,mapping,reference)
    grid,digest=plans(cohort,history,rotation,filters)
    old=root.parent/"20261228_v06"
    require(verified(old/"features")[0]["scores_sha256"]==FEATURES, "Unknown features")
    panels=[inputs(old,j) for j in range(5)]
    x=np.vstack([item[2] for item in panels])
    y=np.vstack([item[3] for item in panels])
    require(x.shape==(8500,261) and y.shape==(8500,8), "Feature dimensions")
    np.testing.assert_array_equal(y,[[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES]
                                     for r in cohort[0][:8500]])
    if composition:
        x=composition_only(x,cohort[0][:8500])
    train_grid(x,y,grid,out,digest,FEATURES,True,composition_only=composition)


def train_grid(x,y,grid,out,digest,features,traditional,**metadata):
    import torch
    out.mkdir()
    observations,files=[],{}
    reference_predictions={}
    for sp,turn,arm,q,kin in grid:
        print(sp,turn,arm,flush=True)
        for seed in SEEDS:
            for mode in MODES:
                name=f"{sp}_{turn}_{arm}_{seed}_{mode}"
                folder=out/name
                records=list(fit(x,y,q,mode,seed,traditional,folder))
                files[name]={k:sha(folder/k) for k in ("predictions.npz","states.pt")}
                with np.load(folder/"predictions.npz",allow_pickle=False) as f:
                    ids=f["ids"]
                    local={k:f[k] for k in ROLES}
                    for k in ROLES:
                        np.testing.assert_array_equal(ids[local[k]],q[k])
                    for r in records:
                        a,stage=r["assay"],r["stage"]
                        p=f[a+"_"+stage].astype(float)
                        if arm=="family":
                            key=(sp,seed,mode,a,stage)
                            ref=reference_predictions.setdefault(key,(ids,p,r["epoch"]))
                            np.testing.assert_array_equal(ref[0],ids)
                            np.testing.assert_array_equal(ref[1],p)
                            require(ref[2]==r["epoch"], "Different family checkpoint")
                        for j,t in enumerate(TISSUES):
                            values=metrics(y[ids,4*ASSAYS.index(a)+j],p[:,j],local)
                            observations.append(dict(source=sp,rotation=turn,method=arm,seed=seed,mode=mode,
                                 assay=a,stage=stage,tissue=t,epoch=r["epoch"],**kin,**values))
    require(len(observations)==1536 and len(files)==144, "Missing fits")
    sums=defaultdict(list)
    for r in observations:
        if r["method"]=="family":
            k=tuple(r[i] for i in ("source","seed","mode","assay","stage","tissue"))
            sums[k].append([r["val_gap"],r["test_gap"]])
    for pairs in sums.values():
        require(len(pairs)==3 and np.max(np.abs(np.sum(pairs,axis=0)))<1e-12, "Family cycle failed")
    save(out,observations,filters=digest,features=features,graph=GROUPS,files=files,seeds=SEEDS,
         **metadata,torch=str(torch.__version__),note="Internal crossover on old groups. No selection by holdout.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","history","rotation","filters","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument('--composition',action='store_true',help='Use only GC and CpG in the 261-column model')
    run(**vars(p.parse_args()))
