"""Conditional paired liver refits and leave-one-individual-out sensitivity."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from liver_fit import ARMS,INPUT,SEEDS,assignment,fit,labels,prepare
from zsv import save

SOURCES=("human","mouse")


def resample(blocks,plans,seed):
    """Resample entire blocks within joint inclusion strata across directions and arms."""
    membership=defaultdict(list)
    for key,q in plans.items():
        for role,idx in q.items():
            names=[blocks[i] for i in idx]
            if len(names)!=len(set(names)):
                raise ValueError("Repeated original component")
            for b in names:
                membership[b].append((key,role))
    strata=defaultdict(list)
    for b in sorted(membership):
        strata[tuple(sorted(membership[b]))].append(b)
    rng=np.random.default_rng(seed)
    frequencies=Counter()
    for signature in sorted(strata):
        group=strata[signature]
        for j in rng.integers(len(group),size=len(group)):
            frequencies[group[j]]+=1
    result={}
    for key,q in plans.items():
        draws={}
        for role,idx in q.items():
            draws[role]=np.repeat(idx,[frequencies[blocks[i]] for i in idx])
            if len(draws[role])!=len(idx):
                raise ValueError("Role size changed")
        result[key]=draws
    return result,len(strata),sum(len(s)==1 for s in strata.values())


def preflight(rows,data,features,n):
    for sp in SOURCES:
        for arm in ARMS:
            ids=data[sp+"_"+arm]
            if len(ids)<n or any(not np.isfinite(x[ids]).all() for x in features.values()):
                raise ValueError("Incomplete eligible pool")
            if len(set(rows[i]["block"] for i in ids))!=len(ids):
                raise ValueError("Repeated source block")


def draw(spec):
    j,excluded,unit,seed=spec
    data,rows,features,out=STATE
    boot=excluded=="none" and j<199
    order=1595000+j if boot else 155400
    plans={(sp,arm):assignment(data,rows,sp,order,arm,525) for sp in SOURCES for arm in ARMS}
    blocks=[r["block"] for r in rows]
    if boot:
        plans,nstrata,singletons=resample(blocks,plans,1596000+j)
    else:
        nstrata=singletons=0
    base=out/f"draw_{j:04}"
    base.mkdir()
    records=[]
    for (sp,arm),q in plans.items():
        obs=labels(data,sp,q,"all")
        if excluded!="none":
            for role in obs:
                if (role in ("train","source_val"))==(sp==excluded):
                    obs[role]=np.delete(obs[role],unit,axis=1)
                    if obs[role].shape[1]<1:
                        raise ValueError("Empty donor set")
        trained={blocks[i] for i in q["train"]}
        rates={k+"_kin":sum(blocks[i] in trained for i in q[k]) for k in ("val","test","zsv")}
        if rates["zsv_kin"]:
            raise ValueError("External exposure")
        for model,x in features.items():
            name=sp+"_"+arm+"_"+model
            for r,_ in fit(x,q,obs,seed,base/name):
                records.append(dict(draw=j,excluded=excluded,unit=unit,seed=seed,order=order,
                                    source=sp,method=arm,model=model,strata=nstrata,singletons=singletons,
                                    unique_train=len(set(q["train"])),**rates,**r))
    if len(records)!=36:
        raise ValueError("Incomplete draw")
    return records


def run(root,panel,out,workers,graph=None,intervals=None):
    import torch
    global STATE
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data,rows,features=prepare(root,panel)
    if (graph is None)!=(intervals is None):
        raise ValueError("Both group mapping and assembly checks are required")
    out.mkdir()
    extra={}
    if graph is not None:
        from liver_rebuild import rebuild
        data,rows,extra=rebuild(data,rows,graph,intervals,out)
    preflight(rows,data,features,525)
    STATE=(data,rows,features,out)
    schedule=[(j,"none",-1,1597000+j) for j in range(199)]
    for sp in SOURCES:
        for unit in range(data[sp+"_labels"].shape[1]):
            for seed in SEEDS:
                schedule.append((len(schedule),sp,unit,seed))
    if graph is not None:
        if len(schedule)!=229:
            raise ValueError("Unexpected number of donor runs")
        for seed in SEEDS:
            schedule.append((len(schedule),"none",-1,seed))
    results=[]
    with get_context("fork").Pool(workers) as pool:
        for j,part in enumerate(pool.imap(draw,schedule)):
            results.extend(part)
            if j%5==0:
                print(j,len(schedule),len(results),flush=True)
    save(out,results,panel=INPUT,workers=workers,train=525,draws=199,**extra,
         note="Paired block resampling stratified by joint assignment after source reallocation. Each leave-out drops one biological unit in both directions. Conditional on previously used families and tracks.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("root","panel","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--graph",type=Path)
    p.add_argument("--intervals",type=Path)
    run(**vars(p.parse_args()))
