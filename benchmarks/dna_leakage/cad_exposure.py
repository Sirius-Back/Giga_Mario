"""Audit potential coordinate exposure to the public 131k Caduceus HG38 loader."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from caduceus_cpu import WEIGHTS
from external_fit import ROLES
from profile_panel import sha
from quantitative_grid import GROUPS, locked, plan
from tissue_data import check
from zsv import save

INPUT=2**17
SPAN=2**20
BED="42a81b3240ad9e7868053101f166b71f1da8db6c757abb8bb407b9d7cb2024c2"
SIZES="e1d9152418038457a959e949d99c9caf7ae3e4f87cfbb4ffe7d8b9a54ba1202b"
LOADER="0060a6d8079b6a040fc55d505e15972a327b70a6"
REVISION="b0477522ac5d044ad03578aa724ec8e4bdbd405b"


def starts(start,length):
    """The public dataset replaces BED end, then splits the span and shifts at the edge."""
    if start<0 or start+INPUT>length:
        raise ValueError("Invalid source coordinates")
    return [min(start+i,length-INPUT) for i in range(0,SPAN,INPUT)]


def contact(xs,start,width=300):
    """Count any overlap and containment in at least one individual model input."""
    if start<0 or not 0<width<=INPUT:
        raise ValueError("Invalid query")
    i=bisect_right(xs,start-INPUT)
    j=bisect_left(xs,start+width)
    full=bisect_left(xs,start+width-INPUT)<bisect_right(xs,start)
    return int(i<j),int(full)


def load_bed(bed,sizes):
    check(bed,BED,"sha256")
    check(sizes,SIZES,"sha256")
    with sizes.open() as f:
        lengths={c:int(n) for c,n in csv.reader(f,delimiter="\t")}
    index=defaultdict(list)
    counts=Counter()
    with bed.open() as f:
        for chrom,s,e,role in csv.reader(f,delimiter="\t"):
            if int(e)-int(s)!=INPUT:
                raise ValueError("Wrong BED width")
            counts[role]+=1
            index[chrom,role,"bed"].append(int(s))
            index[chrom,role,"loader"].extend(starts(int(s),lengths[chrom]))
    if counts!=dict(train=34021,valid=2213,test=1937):
        raise ValueError("Wrong split sizes")
    for key,v in index.items():
        v.sort()
    return lengths,index


def crosscheck(index,lengths):
    """Second construction via an array of tile ends and chromosome-edge clipping."""
    for (chrom,role,kind),v in index.items():
        if kind=="bed":
            ends=np.asarray(v)[:,None]+np.arange(INPUT,SPAN+1,INPUT)
            expected=np.minimum(ends,lengths[chrom])-INPUT
            np.testing.assert_array_equal(np.sort(expected.ravel()),index[chrom,role,"loader"])


def flags(index,chrom,start):
    result={}
    for role in ("train","valid","test"):
        for kind in ("bed","loader"):
            xs=index.get((chrom,role,kind),())
            overlap,full=contact(xs,start)
            result[kind+"_"+role]=overlap
            result[kind+"_"+role+"_full"]=full
    if result["bed_train"]>result["loader_train"] or result["bed_train_full"]>result["loader_train_full"]:
        raise ValueError("Lost first tile")
    result["new_train"]=result["loader_train"]-result["bed_train"]
    result["new_full"]=result["loader_train_full"]-result["bed_train_full"]
    result["train_and_heldout"]=int(result["loader_train"] and
                                    (result["loader_valid"] or result["loader_test"]))
    return result


def run(root,mapping,reference,bed,sizes,out):
    if out.exists():
        raise FileExistsError(out)
    info=root/"input/cad"
    model=json.loads((info/"model.json").read_text())
    if model["commit"]!=REVISION or model["sha256"]!=WEIGHTS or sha(info/"model.safetensors")!=WEIGHTS:
        raise ValueError("Wrong checkpoint")
    lengths,index=load_bed(bed,sizes)
    crosscheck(index,lengths)
    cohort=locked(root,mapping,reference)
    rows=cohort[0]
    groups={}
    for tag,q in plan(cohort,0):
        for role in ROLES:
            if (tag["source"]=="human")!=(role in ("train","source_val")):
                continue
            key=role,tag["method"] if role=="train" else "shared"
            np.testing.assert_array_equal(groups.setdefault(key,q[role]),q[role])
    if len(groups)!=9:
        raise ValueError("Incomplete human roles")
    summaries=[]
    for (role,arm),ids in sorted(groups.items()):
        counter=Counter()
        for i in ids:
            r=rows[i]
            chrom,start=r["chrom"],int(r["start"])
            if r["species"]!="human" or len(r["dna"])!=300 or not 0<=start<=lengths[chrom]-300:
                raise ValueError("Invalid human interval")
            counter.update(flags(index,chrom,start))
        if len(set(cohort[2][ids]))!=len(ids) and role!="train":
            raise ValueError("Repeated evaluation component")
        summaries.append(dict(role=role,arm=arm,n=len(ids),**counter))
    out.mkdir()
    save(out,summaries,graph=GROUPS,assignment_source=cohort[-1],cad=REVISION,weights=WEIGHTS,
         loader=LOADER,bed=BED,sizes=SIZES,input=INPUT,span=SPAN,
         note="Potential coordinate exposure, human roles only. No training logs or base-level identity.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","bed","sizes","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
