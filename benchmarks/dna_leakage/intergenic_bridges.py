"""Trace links between alignment chains before and after the historical exclusion."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from intergenic_history import CANDIDATES
from intergenic_liver import QUARANTINE
from tissue_data import check
from windows import Components
from zsv import save

MAPPED="83fa5c270202ea1f6a6c66971c0a26ca30414780555d73d97e57d22c0b16e71d"
STAGES=("parent","spatial","full","after_history","after_projection","strict")


def read(path,sha):
    check(path,sha,"sha256")
    with path.open() as f:
        return list(csv.DictReader(f,delimiter="\t"))


def components(points,rows,mapped,w,stage):
    if stage not in STAGES:
        raise ValueError("Invalid graph")
    visible={i for i,r in mapped.items() if r["local_pass"]=="1"}
    if stage=="strict":
        visible={i for i,r in mapped.items() if r["coarse_pass"]=="1"}
        if any(mapped[i]["local_pass"]!="1" for i in visible):
            raise ValueError("Strict panel outside local panel")
    pool=set(rows)
    if stage=="after_history":
        pool={i for i,r in rows.items() if r["keep"]=="1"}
    if stage in ("after_projection","strict"):
        pool=visible
    if not visible or not visible<=pool:
        raise ValueError("Inconsistent inclusion")
    g=Components(pool)
    labels={}
    for i in pool:
        for name in ("forward","back"):
            g.link(i,labels.setdefault((name,points[i][name]),i))
        if stage in ("full","after_history"):
            g.link(i,labels.setdefault(("local",rows[i]["local"]),i))
        if stage in ("after_projection","strict"):
            g.link(i,labels.setdefault(("joint",mapped[i]["local_joint"]),i))
        if stage=="strict":
            g.link(i,labels.setdefault(("strict",mapped[i]["coarse_joint"]),i))
    if stage=="spatial":
        for sp in ("human","mouse"):
            prev=None
            for c,x,i in sorted((points[i][sp],int(points[i]["start_"+sp[0]]),i) for i in pool):
                if prev and c==prev[0] and x<prev[1]+w:
                    g.link(prev[2],i)
                prev=c,x,i
    if stage in ("full","strict"):
        observed,expected={},{}
        for i in pool:
            label=rows[i]["coarse"] if stage=="full" else mapped[i]["coarse_joint"]
            key=g.find(i)
            if observed.setdefault(key,label)!=label or expected.setdefault(label,key)!=key:
                raise ValueError("Component partition changed")
    return {i:g.find(i) for i in sorted(visible)},len(pool)


def best_small(sizes):
    """Exact attainable size of the smaller side of a two-way whole-component partition."""
    bits=1
    total=0
    for n in sizes:
        if n<1:
            raise ValueError("Nonpositive component")
        bits |= bits<<n
        total+=n
    return (bits & ((1<<(total//2+1))-1)).bit_length()-1


def summarize(points,rows,mapped,w):
    if set(mapped)!={i for i,r in rows.items() if r["keep"]=="1"}:
        raise ValueError("Historical quarantine differs")
    for stage in STAGES:
        labels,n=components(points,rows,mapped,w,stage)
        counts=Counter(labels.values())
        largest=max(counts.values())
        outside=len(labels)-largest
        # The smaller of two disjoint pools must exclude at least one largest component.
        upper=min(len(labels)//2,outside)
        yield dict(width=w,stage=stage,pool=n,measured=len(labels),groups=len(counts),
                   largest=largest,outside=outside,smaller_upper=upper,smaller_max=best_small(counts.values()),
                   human_chromosomes=max(len({points[i]["human"] for i,k in labels.items() if k==j})
                                         for j,c in counts.items() if c==largest),
                   mouse_chromosomes=max(len({points[i]["mouse"] for i,k in labels.items() if k==j})
                                         for j,c in counts.items() if c==largest))


def run(candidates,history,liver,out):
    points=read(candidates,CANDIDATES)
    quarantine=read(history/"quarantine.tsv",QUARANTINE)
    projected=read(liver/"mapped.tsv",MAPPED)
    result=[]
    for w in (300,2114):
        rows={int(r["pair"]):r for r in quarantine if int(r["width"])==w}
        mapped={int(r["pair"]):r for r in projected if int(r["width"])==w}
        result.extend(summarize(points,rows,mapped,w))
    out.mkdir()
    save(out,result,candidates=CANDIDATES,quarantine=QUARANTINE,mapped=MAPPED,
         note="All but the strict row count the same locally retained pairs per width. "
              "Post-exclusion links are sensitivity analyses only. No roles are assigned.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("candidates","history","liver","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
