"""Audit optimistic cattle/pig capacity using only archived coordinate counts."""
import argparse
from collections import Counter
from pathlib import Path

from intergenic_bridges import read
from intergenic_repeats import write
from livestock_projection import PANEL
from rodent_primate_attrition import counts
from rodent_primate_union import capacity

DETAIL="b16a36900faf91c8ea54cf13cd756f9460de37de3b49a9c611c70e0f96f5053b"


def screens(rows):
    for rule in ("strict","contact_only"):
        keep=Counter(r["group"] for r in rows if not int(r["history_group"]) and
                     (rule=="contact_only" or not int(r["uncertain_group"])))
        _,bounds=capacity(keep.values())
        for row in bounds:
            yield dict(rule=rule,groups=len(keep),pairs=sum(keep.values()),**row)


def run(intervals,projection,out):
    a=read(intervals/"candidates.tsv",PANEL)
    b=read(projection/"pairs.tsv",DETAIL)
    summary=list(counts(a,b))
    if len(b)!=31850 or [r["groups"] for r in summary if r["assembly"]=="union"]!=[31850,404,394]:
        raise ValueError("Unexpected projection counts")
    print(write(out,list(screens(b))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("intervals","projection","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
