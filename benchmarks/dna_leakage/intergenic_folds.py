"""Upper bounds for paired intergenic coverage in native FOLD_1 contexts."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

from Bio import SeqIO
from fold_capacity import pack
from fold_exposure import HALF, QUERY, REGIONS, SCORE, SHIFT, folds, hit
from intergenic_history import ARCHIVE, CANDIDATES, records, rows
from tissue_data import GENOMES, check
from zsv import save

STEPS=("target","bounds","train","validation","history","extended")
SIDES=("human","mouse")


def options(x,track,length,old):
    d=SCORE-QUERY
    points=track["test"]
    current=points[bisect_left(points,x-d):bisect_right(points,x+d)]
    yield current
    current=[a for a in current if HALF<=a<=length-HALF]
    yield current
    current=[a for a in current if not hit(track["train"],a,2*HALF+SHIFT)]
    yield current
    current=[a for a in current if not hit(track["kept_val"],a,2*HALF)]
    yield current
    current=[a for a in current if not any(hit(v,a,HALF+w) for w,v in old.items())]
    yield current
    yield [a for a in current if not any(hit(v,a,2*HALF) for v in old.values())]


def historical(archive):
    import gzip
    import hashlib
    with gzip.open(archive,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE:
            raise ValueError("Invalid archive")
    old=defaultdict(lambda:defaultdict(list))
    for kind,_,sp,c,x,_,s in records(archive):
        sp,c=sp.decode("ascii"),c.decode("ascii")
        if kind!="pair" and sp in SIDES:
            w=len(s)//2
            old[sp,c][w].append(x+w)
    if {sp for sp,c in old}!=set(SIDES):
        raise ValueError("Missing historical chromosomes")
    for sizes in old.values():
        for v in sizes.values():
            v.sort()
    return old


def bound(sides,step):
    human,mouse=(set(sides[sp]) for sp in SIDES)
    both=human&mouse
    report=dict(stage=step,human=len(human),mouse=len(mouse),paired=len(both))
    for sp in SIDES:
        groups=defaultdict(set)
        for i in both:
            chrom,points=sides[sp][i]
            groups[chrom].update(points)
        report[sp+"_anchors"]=sum(map(len,groups.values()))
        report[sp+"_pack"]=sum(len(pack(v)) for v in groups.values())
    report["upper"]=min(len(both),report["human_pack"],report["mouse_pack"])
    return report


def run(candidates,archive,regions,hg38,mm10,out):
    old=historical(archive)
    points=list(rows(candidates,CANDIDATES))
    pool={k:{s:{} for s in SIDES} for k in STEPS}
    for sp,ref in zip(SIDES,(hg38,mm10)):
        check(ref,GENOMES[sp][2])
        lengths={r.id:len(r) for r in SeqIO.parse(str(ref),"twobit")}
        by=folds(regions/("sequences_"+sp+".bed.gz"),sp)
        for i,r in enumerate(points):
            c=r[sp]
            x=int(r["start_"+sp[0]])+QUERY
            for stage,anchors in zip(STEPS,options(x,by[c],lengths[c],old[sp,c]),strict=True):
                if anchors:
                    pool[stage][sp][i]=(c,anchors)
    results=[bound(pool[k],k) for k in STEPS]
    out.mkdir()
    save(out,results,n=len(points),regions=REGIONS,candidates=CANDIDATES,archive=ARCHIVE,
         width=2*HALF,shift=SHIFT,scored=2*SCORE,
         note="Separate per-species packings bound a joint assignment from above. "
              "No screening for sequence matches or assay availability. GRCm39 has no mm10 coordinates.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("candidates","archive","regions","hg38","mm10","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
