"""Evaluate one fixed, label-free candidate allocation for adult liver ATAC."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
from pathlib import Path

from intergenic_joint import PAIRS, RESERVE, load_tables
from intergenic_repeats import write
from zsv import save

MINIMUM={"cal":100,"source_val":150,"val":300,"test":300}
TRAIN=550
ARMS=("naive","hf25","hf60","chain")


def rank(value):
    return hashlib.sha256(("DNA-1639/v1/"+str(value)).encode("ascii")).digest()


def assign(chains):
    groups=sorted(set(chains.values()),key=rank)
    if len(groups)!=257:
        raise ValueError("Wrong number of visible chains")
    by_group=dict(zip(groups,["cal"]*26+["source_val"]*26+["val"]*39+["test"]*39+["pool"]*127))
    return {i:by_group[c] for i,c in chains.items()}


def allowed(roles,groups,source):
    """The common source pool excludes calibration and stopping contacts at either threshold."""
    candidates={i for i,k in roles.items() if k in ("pool","val","test")}
    controls={i for i,k in roles.items() if k in ("source_val","cal")}
    queries={i for i,k in roles.items() if k in ("val","test")}
    clean={}
    conflicts={}
    for t in (25,60):
        graph=groups[t]
        banned={graph[i][source] for i in controls}
        candidates-={i for i in candidates if graph[i][source] in banned}
        target={graph[i][1-source] for i in queries}
        clean[t]={i for i in candidates if graph[i][source] not in target}
        parts={k:{graph[i][source if k in ("cal","source_val") else 1-source]
                  for i,s in roles.items() if s==k} for k in MINIMUM}
        for a,b in combinations(parts,2):
            conflicts[f"{a}_{b}_{t}"]=len(parts[a]&parts[b])
    return dict(naive=candidates,hf25=candidates&clean[25],hf60=candidates&clean[60],
                chain={i for i in candidates if roles[i]=="pool"}),conflicts


def exposure(chains,groups,source,train,queries):
    chosen=set(train)
    native={t:{g[i][source] for i in chosen} for t,g in groups.items()}
    blocks={chains[i] for i in chosen}
    relatives={i for i in queries if chains[i] in blocks}
    aligned=chosen&queries
    info=dict(n=len(queries),paired=len(aligned),paired_groups=len({chains[i] for i in aligned}),
              chain=len(relatives),chain_groups=len({chains[i] for i in relatives}))
    for t,g in groups.items():
        info[f"hf{t}"]=sum(g[i][1-source] in native[t] for i in queries)
    return info


def run(folder,out):
    if out.exists():
        raise FileExistsError(out)
    chains,grid=load_tables(folder)
    groups={t:grid[500,t] for t in (25,60)}
    roles=assign(chains)
    n=Counter(roles.values())
    if sum(n.values())!=2901:
        raise ValueError("Changed visible count")
    entries=[]
    scores=[]
    for source,sp in enumerate(("human","mouse")):
        pools,contacts=allowed(roles,groups,source)
        order=sorted(chains,key=lambda i:rank("order/"+str(i)))
        fits={arm:[i for i in order if i in pools[arm]][:TRAIN] for arm in ARMS}
        if any(len(v)!=TRAIN for v in fits.values()):
            raise ValueError("Insufficient candidate budget")
        ids={a:{i:j for j,i in enumerate(t)} for a,t in fits.items()}
        for i in sorted(chains):
            entries.append(dict(source=sp,pair=i,chain=chains[i],role=roles[i],
                                **{"order_"+a:ids[a].get(i,-1) for a in ARMS}))
        for arm,train in fits.items():
            for role in ("val","test"):
                q={i for i in roles if roles[i]==role}
                counts=exposure(chains,groups,source,train,q)
                if arm!="naive" and counts[arm]:
                    raise ValueError("Unfiltered known contact")
                scores.append(dict(source=sp,method=arm,query=role,eligible=len(pools[arm]),
                                   train=len(train),train_groups=len({chains[i] for i in train}),
                                   **counts,**contacts))
    out.mkdir()
    save(out,scores,allocation=write(out/"allocation.tsv",entries),reservation=RESERVE,pairs=PAIRS,
         counts=dict(n),minimum=MINIMUM,short=[k for k,v in MINIMUM.items() if n[k]<v],
         control_contacts=any(any(x[f"{a}_{b}_{t}"] for a,b in combinations(MINIMUM,2)
                                  for t in (25,60)) for x in scores),
         note="Feasibility only. No assay access or training authority. Reserve outside all tables.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
