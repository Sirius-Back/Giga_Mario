"""Audit joint isolation under chain and native hashFrag groups before assay access."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from intergenic_bridges import best_small, read
from intergenic_repeats import write
from windows import Components
from zsv import save

RESERVE="f11d1840ed3e4ac7deeb0f954709b775dee5af30b0ca8ac875379c2583cb06ad"
PAIRS="11453bdf4cd349673905cf5ea73026fb2acbc3ddede80787c07c976a072e1df7"
SIDES={"chain":(),"human":("human",),"mouse":("mouse",),"both":("human","mouse")}


def load_tables(folder):
    reservation=read(folder/"reservation.tsv",RESERVE)
    visible={int(x["pair"]):int(x["group"]) for x in reservation if x["role"]=="visible"}
    if len(visible)!=2901 or len(set(visible.values()))!=257:
        raise ValueError("Unexpected visible panel")
    grid=defaultdict(dict)
    for r in read(folder/"pairs.tsv",PAIRS):
        i=int(r["pair"])
        k=int(r["limit"]),int(r["threshold"])
        if i not in visible or visible[i]!=int(r["chain"]) or i in grid[k]:
            raise ValueError("Unregistered, duplicate or reserved pair")
        groups=tuple(int(r[s+"_group"]) for s in SIDES["both"])
        if (groups[0]==groups[1])!=bool(int(r["connected"])):
            raise ValueError("Inconsistent component labels")
        grid[k][i]=groups
    if set(grid)!={(cap,t) for cap in (500,11604) for t in (25,60)}:
        raise ValueError("Unexpected thresholds")
    for t in (25,60):
        if grid[500,t]!=grid[11604,t] or grid[500,t].keys()!=visible.keys():
            raise ValueError("Limits disagree or input panel incomplete")
    return visible,grid


def joint(chains,groups,side):
    """Both assemblies share a single native ID namespace for each threshold."""
    if chains.keys()!=groups.keys() or not chains:
        raise ValueError("Mismatched paired universe")
    graph=Components(set(chains.values()))
    native=defaultdict(set)
    for i,chain in chains.items():
        for sp in SIDES[side]:
            k=groups[i][SIDES["both"].index(sp)]
            native[k].add(chain)
    for block in native.values():
        for chain in block:
            graph.link(min(block),chain)
    labels={i:graph.find(g) for i,g in chains.items()}
    for block in native.values():
        if len({graph.find(g) for g in block})!=1:
            raise ValueError("Component crosses a native group")
    sizes=Counter(labels.values())
    counts=Counter(graph.find(g) for g in set(chains.values()))
    main=min(sizes,key=lambda x:(-sizes[x],x))
    return labels,dict(pairs=len(chains),chains=len(set(chains.values())),
                       native=len(native),bridging=sum(len(g)>1 for g in native.values()),
                       components=len(sizes),largest=sizes[main],largest_chains=counts[main],
                       outside=len(chains)-sizes[main],best_small=best_small(sizes.values()))


def run(folder,out):
    if out.exists():
        raise FileExistsError(out)
    visible,grid=load_tables(folder)
    scores,detail=[],[]
    for (cap,t),groups in sorted(grid.items()):
        for side in SIDES:
            labels,summary=joint(visible,groups,side)
            scores.append(dict(limit=cap,threshold=t,side=side,**summary))
            if cap==500 and side=="both":
                detail.extend(dict(threshold=t,pair=i,chain=visible[i],joint=j)
                              for i,j in sorted(labels.items()))
    out.mkdir()
    save(out,scores,reservation=RESERVE,pairs=PAIRS,components=write(out/"components.tsv",detail),
         note="Strict joint closure on the visible panel. No labels or new grouping of reserve inputs.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
