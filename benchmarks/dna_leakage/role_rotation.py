"""Rotate matched promoter pairs through validation, test and internal holdout."""
import argparse
from pathlib import Path

import numpy as np

from intervention import verified
from quantitative_grid import GROUPS, SOURCES, check_windows, locked
from refit_ledger import require
from zsv import save

HISTORY = "9253612da205c472d5ab36ea8870864e64bc6017f5febfa74679ecd7fee582b2"
ROLES = ("val","test","zsv")
SEED = 168200


def triples(features):
    """Match without labels. Use fixed priorities for ties and randomize roles separately."""
    x = np.asarray(features, dtype=int)
    require(x.ndim==2 and x.shape[1]==4 and len(x)>0 and len(x)%3==0, "Incomplete triplets")
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(x))
    remain = np.ones(len(x),dtype=bool)
    scale = np.array([1,3,1,3])
    assign = np.random.default_rng(SEED+1)
    groups = []
    for i in perm:
        if not remain[i]:
            continue
        remain[i] = False
        candidates = perm[remain[perm]]
        distances = np.abs(x[candidates]-x[i]) @ scale
        j,k = candidates[np.argsort(distances,kind="stable")[:2]]
        remain[[j,k]] = False
        groups.append(assign.permutation([i,j,k]))
    return np.array(groups)


def frame(records, rows, blocks, data):
    pairs = {}
    for sp in SOURCES:
        keep = {int(i) for role in ROLES[:2] for i in data[sp+"_"+role]}
        require(len(keep)==850, "Missing ordinary queries")
        group = {}
        for r in records:
            if r["source"]!=sp or r["role"] not in ROLES[:2]:
                continue
            i = int(r["index"])
            require(i in keep and rows[i]["species"]!=sp and rows[i]["role"]==r["role"]
                    and rows[i]["past"]==r["past"], "Different archived role")
            keep.remove(i)
            if r["past"]=="1":
                require(blocks[i] not in group, "Repeated query group")
                group[blocks[i]] = i
        require(not keep and len(group)==843, "Unexpected frame")
        pairs[sp] = group
    require(pairs["human"].keys()==pairs["mouse"].keys(), "Asymmetric groups")
    pairs = np.array([[pairs[sp][g] for sp in SOURCES] for g in sorted(pairs["human"])])
    require(all(rows[i]["mgi"]==rows[j]["mgi"] for i,j in pairs), "Different partners")
    def composition(i):
        s = rows[i]["dna"]
        return s.count("C")+s.count("G"),s.count("CG")
    features = [(*composition(i),*composition(j)) for i,j in pairs]
    return pairs[triples(features)]


def isolate(pool, blocks, assigned):
    seen = set()
    for indices in assigned.values():
        groups = set(blocks[indices])
        require(len(groups)==len(indices) and not seen.intersection(groups), "Leak across roles")
        seen.update(groups)
    hidden = set(blocks[assigned["zsv"]]) | set(blocks[assigned["source_val"]])
    visible = np.array([i for i in pool if blocks[i] not in hidden],dtype=int)
    require(len(set(visible))==len(visible) and not set(visible).intersection(np.concatenate(list(assigned.values()))),
            "Repeated records")
    return visible


def assignments(cohort, records):
    rows, data, blocks, _, _ = cohort
    matched = frame(records,rows,blocks,data)
    for j,sp in enumerate(SOURCES):
        pool = np.random.default_rng(SEED+2+j).permutation(data[sp+"_naive"])
        for turn in range(3):
            q = {r:matched[:,(k+turn)%3,j] for k,r in enumerate(ROLES)}
            q["source_val"] = data[sp+"_source_val"]
            visible = isolate(pool,blocks,q)
            require(all(rows[i]["species"]==sp for i in visible) and len(visible)>=550, "Invalid source pool")
            check_windows(rows,dict(q,train=visible))
            yield sp,turn,q,visible


def run(root,mapping,reference,history,out):
    if out.exists():
        raise FileExistsError(out)
    info,records = verified(history)
    require(info["scores_sha256"]==HISTORY and info["graph"]==GROUPS, "Unknown history")
    cohort = locked(root,mapping,reference)
    rows,_,blocks,_,ref = cohort
    output = []
    for sp,turn,q,visible in assignments(cohort,records):
        for role,indices in dict(q,pool=visible).items():
            for position,i in enumerate(indices):
                s = rows[i]["dna"]
                output.append(dict(source=sp,rotation=turn,role=role,position=position,index=int(i),
                                   group=blocks[i],gc=s.count("C")+s.count("G"),cpg=s.count("CG")))
    out.mkdir()
    save(out,output,history=HISTORY,graph=GROUPS,reference=ref,seed=SEED,
         note="Retrospective three-way control. The pool excludes all source validation and current holdout groups.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","history","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
