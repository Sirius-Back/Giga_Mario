"""Label-blind family removal and size-matched replacements on fixed reciprocal queries."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from intervention import verified
from stress import hashfrag
from zsv import save

DIRECTIONS=("human","mouse")
ARMS=("naive","family","hf_w7_t25","hf_w5_t20","hf_w7_t45","hf_w7_t60")


def assign(rows,g,source,n):
    candidates=[i for i,r in enumerate(rows) if r["species"]==source and r["role"] in ("source","test","val")]
    reserve=[i for i,r in enumerate(rows) if r["species"]==source and r["role"]=="reserve"]
    queries=[i for i,r in enumerate(rows) if r["species"]!=source and r["role"] in ("val","test")]
    forbidden={g[i] for i in queries}
    keep=[i for i in candidates if g[i] not in forbidden]
    clean=[i for i in reserve if g[i] not in forbidden]
    need=len(candidates)-len(keep)
    if len(candidates)!=n//2 or len(queries)!=n//5:
        raise ValueError("Invalid roles")
    info=dict(removed=need,available=len(clean),status="short" if need>len(clean) else "ok",
              val_kin="",test_kin="",n=n//10,training=len(candidates))
    if need>len(clean):
        return info,None
    replacements=iter(clean)
    tr=[i if g[i] not in forbidden else next(replacements) for i in candidates]
    if {g[i] for i in tr}&forbidden:
        raise ValueError("Crossing")
    families={rows[i]["block"] for i in tr}
    for k in ("val","test"):
        info[k+"_kin"]=sum(rows[i]["block"] in families for i in queries if rows[i]["role"]==k)
    return info,tr


def run(source,out,panel,arm):
    meta,allrows=verified(source)
    rows=[r for r in allrows if int(r["panel"])==panel]
    out.mkdir(parents=True)
    visible=[i for i,r in enumerate(rows) if r["role"] not in ("support","zsv")]
    order=np.random.default_rng(1522+panel).permutation(visible)
    if arm in ("naive","family"):
        g={i:i if arm=="naive" else rows[i]["mgi"] for i in order}
    else:
        if arm in ("hf_w7_t45","hf_w7_t60"):
            from types import SimpleNamespace
            from hashFrag.modules import identify_homologous_groups_module
            original=out.parent/"hf_w7_t25"
            old,_=verified(original)
            if old["cohort"]!=meta["scores_sha256"]:
                raise ValueError("Cohort mismatch")
            blast=original/"blast"
            if (blast/"panel.fa").read_text()!="".join(f">s{j}\n{rows[i]['dna']}\n" for j,i in enumerate(order)):
                raise ValueError("Query order")
            path=out/"groups.tsv"
            identify_homologous_groups_module.run(SimpleNamespace(hits_path=str(blast/"hits.tsv"),
                threshold=int(arm[-2:]),output_path=str(path)))
            groups={}
            for line in path.read_text().splitlines():
                token,group=line.split("\t")
                if not token.endswith("_Reversed"):
                    groups[int(token[1:])]=group
            if set(groups)!=set(range(len(order))):
                raise ValueError("Grouping IDs")
        else:
            word,t=(7,25) if arm=="hf_w7_t25" else (5,20)
            (name,groups),=hashfrag(out/"blast",[rows[i]["dna"] for i in order],word,(t,))
            if name!=arm:
                raise ValueError("Grouping")
        g={i:groups[j] for j,i in enumerate(order)}
    stats=[]
    ids={}
    for sp in DIRECTIONS:
        info,tr=assign(rows,g,sp,meta["size"])
        if tr is not None:
            ids[sp]=tr
        stats.append(dict(panel=panel,source=sp,method=arm,largest=max(Counter(g.values()).values()),**info))
    np.savez(out/"training.npz",index=order,groups=[str(g[i]) for i in order],**ids)
    save(out,stats,cohort=meta["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--panel",type=int,required=True)
    run(**vars(p.parse_args()))
