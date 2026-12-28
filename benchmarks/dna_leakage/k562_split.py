"""Indivisible external components and label-blind K562 assignments."""
import argparse
import hashlib
from collections import Counter,defaultdict
from pathlib import Path
import random

import numpy as np

from coding import union
from intervention import verified
from quota import allocate_checked
from quota_check import feasible
from reassign import canonical
from stress import hashfrag
from windows import Components
from zsv import save,integrity

RC=str.maketrans("ACGT","TGCA")


def neighbours(rows,k=31,flank=1000):
    uf=Components(range(len(rows)))
    seen={}
    last={}
    for i in sorted(range(len(rows)),key=lambda i:(rows[i]["chrom"],int(rows[i]["start"]))):
        r=rows[i]
        c=r["chrom"]
        if c in last and int(r["start"])-int(rows[last[c]]["start"])<200+flank:
            uf.link(last[c],i)
        last[c]=i
        s=r["dna"]
        rev=s.translate(RC)[::-1]
        for j in range(len(s)-k+1):
            word=min(s[j:j+k],rev[len(s)-k-j:len(s)-j])
            uf.link(i,seen.setdefault(word,i))
    return {i:uf.find(i) for i in range(len(rows))}


def strong(d,seq):
    for _ in hashfrag(d,seq,7,(45,)):
        pass
    uf=Components(range(len(seq)))
    with (d/"hits.tsv").open() as f:
        for line in f:
            a,b,v=line.split()
            if float(v)>=45:
                uf.link(int(a.split("_")[0][1:]),int(b.split("_")[0][1:]))
    return {i:uf.find(i) for i in range(len(seq))}


def pack(g,n=1500):
    ids=defaultdict(list)
    for i,k in g.items():
        ids[k].append(i)
    rng=random.Random(1485)
    bags=list(ids.values())
    rng.shuffle(bags)
    bins=[[] for _ in range(10)]
    target=[n//5]*5+[n*4//5]*5
    for bag in bags:
        if len(bag)>25:
            continue
        options=[j for j in range(10) if len(bins[j])+len(bag)<=target[j]]
        if not options:
            continue
        idx=rng.choices(options,weights=[target[j]-len(bins[j]) for j in options])[0]
        bins[idx].extend(bag)
    if list(map(len,bins))!=target:
        raise ValueError(f"Shortfall: {list(map(len,bins))}")
    for q in bins:
        rng.shuffle(q)
    return [(bins[i+5],bins[i]) for i in range(5)]


def methods(rows,d):
    seq=[r["dna"] for r in rows]
    yield "random",dict(enumerate(range(len(rows))))
    for m,g in hashfrag(d/"w7",seq,7,(25,)):
        yield m,g
        yield "union",union(g,neighbours(rows))
    yield from hashfrag(d/"w5",seq,5,(20,))


def run(source,out):
    base,rows=verified(source)
    out.mkdir(parents=True,exist_ok=False)
    seq=[r["dna"] for r in rows]
    if "survey" in base:
        path=source/"survey.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=base["survey"]:
            raise ValueError("Survey digest")
        if len(set(min(s,s.translate(RC)[::-1]) for s in seq))!=len(seq):
            raise ValueError("Repeated insert")
        with np.load(path) as f:
            strict,links,graph=({i:int(v) for i,v in enumerate(f[k])} for k in ("strict","high","group"))
    else:
        strict=neighbours(rows,41,0)
        links=strong(out/"survey",seq)
        graph=union(links,neighbours(rows))
    count=Counter(graph.values())
    n=min(1500,(sum(v for v in count.values() if v<=25)//125)*25)
    if n<1000:
        raise ValueError("Insufficient independent regions")
    panels=pack(graph,n)
    np.savez_compressed(out/"graph.npz",group=list(graph.values()),strict=list(strict.values()),
                        high=list(links.values()))
    scores=[]
    used=set()
    for j,(dev,zsv) in enumerate(panels):
        d=out/str(j)
        d.mkdir()
        idx=dev+zsv
        panel={i:seq[t] for i,t in enumerate(idx)}
        fam={i:graph[t] for i,t in enumerate(idx)}
        if used.intersection(fam.values()):
            raise ValueError("Panel overlap")
        used.update(fam.values())
        for name,g in methods([rows[i] for i in dev],d):
            group=canonical([g[i] for i in range(len(dev))])
            assigned,info=allocate_checked(group,14850+j)
            row=dict(panel=j,method=name,**info,feasible=int(feasible(list(Counter(group.values()).values()))))
            if assigned:
                roles={i:assigned.get(i,"zsv") for i in range(n)}
                if len(set((v,roles[i]) for i,v in group.items()))!=len(set(group.values())):
                    raise ValueError("A group split across roles")
                row.update(integrity(panel,fam,roles))
                for label,mapping in (("strict",strict),("high",links)):
                    check=integrity(panel,{i:mapping[t] for i,t in enumerate(idx)},roles)
                    row.update({label+"_"+k:v for k,v in check.items() if k.endswith("_kin")})
                np.savez_compressed(d/f"{name}.npz",index=idx,role=list(roles.values()),group=list(group.values()))
            scores.append(row)
        print(j,len(scores),flush=True)
    save(out,scores,source=base["scores_sha256"],size=n,components=len(count),
         screened=len(rows),large=sum(v for v in count.values() if v>25),
         retained=len(used),seed=1485)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
