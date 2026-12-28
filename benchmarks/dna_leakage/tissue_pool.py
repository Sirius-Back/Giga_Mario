"""Pooled transfer sensitivity on the existing tissue panels with random exposure."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from stress import hashfrag
from tissue_groups import DIRECTIONS
from tissue_replay import quarantine
from zsv import save

COHORT="7911d93e20f885de887230df31fc5ac9c666f03df9310bde60073ec0e97c1d3a"
ARMS=("naive","family","hf_w7_t25","hf_w7_t60")


def design(rows,sp,seed,n=150):
    rng=np.random.default_rng(seed)
    roles=("source","reserve","val","test")
    src=[i for i,r in enumerate(rows) if r["species"]==sp and r["role"] in roles]
    nonquery=[i for i in src if rows[i]["role"] in roles[:2]]
    chrom=[i for i in nonquery if rows[i]["chrom"]=="chr1"]
    available=[i for i in nonquery if rows[i]["chrom"]!="chr1"]
    if len(available)<=n or not chrom:
        raise ValueError("Insufficient independent source controls")
    source_val=rng.permutation(available)[:n]
    held=set(source_val)
    pool=[i for i in src if rows[i]["chrom"]!="chr1" and i not in held]
    target={a:np.array([i for i,r in enumerate(rows) if r["species"]!=sp and r["role"]==a])
            for a in ("val","test","zsv","support")}
    return dict(pool=rng.permutation(pool),source_val=source_val,chrom=np.array(chrom),**target)


def eligible(q,g):
    forbidden={g[i] for k in ("val","test") for i in q[k]}
    return [int(i) for i in q["pool"] if g[i] not in forbidden]


def kin(rows,q,tr,role):
    relatives={rows[i]["block"] for i in tr}
    return sum(rows[i]["block"] in relatives for i in q[role])


def run(root,source,out):
    base,rows=verified(root/"panels")
    if base["scores_sha256"]!=COHORT:
        raise ValueError("Not the frozen panels")
    quarantine(rows)
    out.mkdir()
    seed=15490+DIRECTIONS.index(source)
    q=design(rows,source,seed)
    visible=np.concatenate([q[k] for k in ("pool","val","test")])
    ids=np.random.default_rng(seed+10).permutation(visible)
    if len(set(ids))!=len(ids) or set(ids)&set(np.concatenate([q[k] for k in ("zsv","support","chrom","source_val")])):
        raise ValueError("Grouping access")
    rules=dict(naive={i:i for i in ids},family={i:rows[i]["mgi"] for i in ids})
    for key,g in hashfrag(out/"blast",[rows[i]["dna"] for i in ids],7,(25,60)):
        rules[key]={i:g[j] for j,i in enumerate(ids)}
    arrays=dict(q)
    records=[]
    for arm in ARMS:
        tr=eligible(q,rules[arm])
        arrays[arm]=np.asarray(tr,dtype=int)
        info=dict(source=source,method=arm,pool=len(q["pool"]),available=len(tr),
                  n_chr1=len(q["chrom"]),n_random=len(q["source_val"]),status="ok" if len(tr)>=1500 else "short")
        for a in ("val","test"):
            info[a+"_kin"]=kin(rows,q,tr[:1500],a) if len(tr)>=1500 else ""
        records.append(info)
        print(info,flush=True)
    np.savez(out/"pools.npz",**arrays)
    save(out,records,cohort=COHORT,seed=seed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",choices=DIRECTIONS,required=True)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
