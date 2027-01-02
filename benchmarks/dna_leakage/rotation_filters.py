"""Rebuild visible hashFrag groups from scratch inside each matched rotation."""
import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from intergenic_hashfrag import survey
from intergenic_repeats import write
from intervention import verified
from quantitative_grid import GROUPS, locked
from refit_ledger import require
from role_rotation import HISTORY, SEED, assignments
from tissue_rebuild import validate
from zsv import save

ARMS = ("naive","family","hf_w7_t25","hf_w7_t60")


def visible(q,pool,blocks):
    ids=np.concatenate([pool,q["val"],q["test"]])
    guarded=np.concatenate([q["source_val"],q["zsv"]])
    require(len(set(ids))==len(ids) and not set(blocks[ids]).intersection(blocks[guarded]),
            "Hidden group entered similarity calculation")
    return ids


def candidates(pool,q,group):
    forbidden={group[i] for k in ("val","test") for i in q[k]}
    return [int(i) for i in pool if group[i] not in forbidden]


def restore(cohort,history,rotation):
    m,panel=verified(rotation)
    prior,records=verified(history)
    require(m["graph"]==GROUPS and m["reference"]==cohort[-1] and m["seed"]==SEED
            and m["history"]==prior["scores_sha256"]==HISTORY, "Different design")
    offset=0
    cells=list(assignments(cohort,records))
    for sp,turn,q,pool in cells:
        for role,indices in dict(q,pool=pool).items():
            for j,i in enumerate(indices):
                r=panel[offset]
                require((r["source"],int(r["rotation"]),r["role"],int(r["position"]),int(r["index"]),r["group"])==
                        (sp,turn,role,j,i,str(cohort[2][i])), "Changed rotation")
                offset+=1
    require(offset==len(panel) and len(cells)==6, "Invalid rotation count")
    return m["scores_sha256"], cells


def evaluate(rows,blocks,sp,turn,q,pool,folder):
    ids=visible(q,pool,blocks)
    order=np.random.default_rng(SEED+10+turn).permutation(ids)
    links,_,stats=survey(folder,[rows[i]["dna"].encode("ascii") for i in order],2*len(order))
    require(stats["saturated"]==0 and set(links)=={25,60}, "Unresolved search truncation")
    rules=dict(naive={i:i for i in ids},family={i:blocks[i] for i in ids})
    for t,graph in links.items():
        rules["hf_w7_t"+str(t)]={i:graph.find(j) for j,i in enumerate(order)}
    choices={k:candidates(pool,q,g) for k,g in rules.items()}
    require(set(choices["hf_w7_t25"])<=set(choices["hf_w7_t60"]), "Non-nested hashFrag exclusions")
    details=[dict(source=sp,rotation=turn,index=int(i),**{k:g[i] for k,g in rules.items()}) for i in order]
    counts=[]
    chosen=[]
    for arm in ARMS:
        available=choices[arm]
        require(len(available)>=550, "Insufficient matched training budget")
        train=np.array(available[:550])
        audit=validate(blocks,dict(q,train=train),arm)
        counts.append(dict(source=sp,rotation=turn,method=arm,pool=len(pool),
                           eligible=len(available),train=len(train),**audit,**stats))
        chosen.extend(dict(source=sp,rotation=turn,method=arm,position=j,index=int(i))
                      for j,i in enumerate(train))
    return counts,chosen,details


def run(root,mapping,reference,history,rotation,out):
    if out.exists():
        raise FileExistsError(out)
    require(version("hashFrag")=="1.0.2","Unexpected hashFrag version")
    cohort=locked(root,mapping,reference)
    digest,cells=restore(cohort,history,rotation)
    results,chosen,details=[],[],[]
    for sp,turn,q,pool in cells:
        print(sp,turn,len(pool),flush=True)
        with TemporaryDirectory(prefix="dna1683_") as tmp:
            a,b,c=evaluate(cohort[0],cohort[2],sp,turn,q,pool,Path(tmp)/"search")
        results.extend(a)
        chosen.extend(b)
        details.extend(c)
    out.mkdir()
    save(out,results,graph=GROUPS,rotation=digest,hashfrag=version("hashFrag"),
         blast=subprocess.check_output(["blastn","-version"],text=True).splitlines()[0],
         train=write(out/"train.tsv",chosen),visible=write(out/"visible.tsv",details),
         note="Retroactive control. New search for every source and rotation. No outcomes used.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","history","rotation","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
