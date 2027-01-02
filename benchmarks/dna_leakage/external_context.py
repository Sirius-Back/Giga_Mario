"""Coordinate exposure if a centered 300 bp query is widened. Counts only."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from frozen_tissue import COHORT,EXTERNAL,load
from zsv import save

WIDTHS=(300,2114,16384,32768,49152,131072,524288,1048576)


def distances(queries,references):
    index=defaultdict(list)
    for r in references:
        index[r["species"],r["chrom"]].append(int(r["start"]))
    for xs in index.values():
        xs.sort()
    result=[]
    for q in queries:
        x=int(q["start"])
        xs=index[q["species"],q["chrom"]]
        i=bisect_left(xs,x)
        result.append(min((abs(x-z) for z in xs[max(0,i-1):i+1]),default=float("inf")))
    return result


def overlap(d,width,shift=0):
    if width<=0 or shift<0:
        raise ValueError("Invalid span")
    return sum(int(x<width+2*shift) for x in d)


def run(root,out):
    rows,groups=load(root)
    records=[]
    for sp,g in groups.items():
        get=lambda role:[rows[i] for i in g[role]]
        q=get("zsv")
        audits={"zsv_all_old":(q,rows[:8500]),"zsv_target_val_test":(q,get("val")+get("test")),
                "val_test":(get("val"),get("test")),"source_val_pool":(get("source_val"),get("pool"))}
        for name,(queries,refs) in audits.items():
            ds=distances(queries,refs)
            for w in WIDTHS:
                records.append(dict(source=sp,role=name,width=w,total=len(ds),overlap=overlap(ds,w),
                                    shifted_128=overlap(ds,w,128),clear=len(ds)-overlap(ds,w)))
    out.mkdir()
    save(out,records,external=EXTERNAL,cohort=COHORT,
         scope="Both windows expanded equally on same assembly. Coordinate-only, no extra bases read.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
