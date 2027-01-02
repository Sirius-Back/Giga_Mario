"""Rebuild liver roles under the expanded historical graph before any optimization."""
import csv
import numpy as np
from identity_rescore import GROUPS
from liver_panel import ARMS, ROLES, MAPPING, retained
from tissue_data import check
from independent_pairs import write


def assign_groups(data, rows, groups, valid, split, *, arms=ARMS):
    """Conservative restriction of archived hashFrag pools. All picks are label blind."""
    if len(rows)!=len(groups) or not 0<split<len(rows):
        raise ValueError("Invalid graph")
    old = set(groups[:split])
    failed = {g for i,g in enumerate(groups) if i not in valid}
    new = dict(data)
    ledger = []
    def subset(src, role, ban):
        key = src+"_"+role
        picked = []
        seen = set()
        for i in data[key]:
            if (i<0 or i>=len(groups) or (i>=split)!=(role=="zsv") or
                    (rows[i]["species"]==src)!=(role not in ("val","test","zsv"))):
                raise ValueError("Invalid original role")
            g = groups[i]
            if g not in ban and g not in seen:
                picked.append(i)
                seen.add(g)
        if not picked:
            raise ValueError("No eligible records")
        new[key] = np.asarray(picked, dtype=int)
        ledger.append(dict(source=src, role=role, original=len(data[key]), retained=len(picked)))
        return seen
    for sp in ("human","mouse"):
        roles = {k:subset(sp,k,failed | (old if k=="zsv" else set())) for k in ROLES}
        if sum(map(len,roles.values()))!=len(set.union(*roles.values())):
            raise ValueError("Residual evaluation overlap")
        forbid = failed | roles["zsv"] | roles["source_val"]
        pool = set(data[sp+"_pool"])
        for arm in arms:
            if not set(data[sp+"_"+arm]) <= pool:
                raise ValueError("Unknown source")
            ban = forbid | (roles["val"] | roles["test"] if arm=="family" else set())
            subset(sp,arm,ban)
    return new,[dict(r,block=g) for r,g in zip(rows,groups)],ledger


def rebuild(data,rows,folder,intervals,out):
    check(folder/"groups.tsv",GROUPS,"sha256")
    check(intervals,MAPPING,"sha256")
    with (folder/"groups.tsv").open() as f:
        graph=list(csv.DictReader(f,delimiter="\t"))
    if len(graph)!=len(rows) or any(int(r["index"])!=i or r["gene"]!=rows[i]["gene"] for i,r in enumerate(graph)):
        raise ValueError("Misaligned input")
    with intervals.open() as f:
        valid=retained(rows,list(csv.DictReader(f,delimiter="\t")))
    updated,items,ledger=assign_groups(data,rows,[r["group"] for r in graph],valid,8500)
    digest=write(out/"eligibility.tsv",ledger)
    print("New eligibility",ledger,flush=True)
    return updated,items,dict(graph=GROUPS,eligibility=digest,mapping=MAPPING,original_starts=[229,230])
