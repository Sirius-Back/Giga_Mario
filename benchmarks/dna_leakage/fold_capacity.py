"""Upper bounds for a promoter ZSV with non-overlapping native FOLD_1 inputs."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from Bio import SeqIO

from fold_exposure import HALF, QUERY, SCORE, SHIFT, folds, hit
from frozen_tissue import COHORT, EXTERNAL
from independent_pairs import history, promoter, rows, write
from tissue_data import GENOMES, check, curated

COORDS = "49174f0a99bcdd0fa50005ab23f47fdd4c796bdc7bd75b056fed877d9a9133cf"


def pack(anchors, width=2*HALF):
    """Earliest finish is optimal for equal-width intervals. Check by an independent DP."""
    picked, best = [], [0]
    starts = sorted(set(anchors))
    for j, x in enumerate(starts):
        if not picked or x-picked[-1] >= width:
            picked.append(x)
        prev = bisect_right(starts,x-width,0,j)
        best.append(max(best[-1],1+best[prev]))
    if len(picked)!=best[-1]:
        raise ValueError("Packing failed")
    return picked


def count(anchors, queries):
    a = sorted(set(anchors))
    q = sorted(queries)
    d = SCORE-QUERY
    points = [x for x in a if bisect_left(q,x-d)<bisect_right(q,x+d)]
    covered = sum(bisect_left(a,x-d)<bisect_right(a,x+d) for x in q)
    return len(a), len(pack(a)), covered, len(points), len(pack(points))


def available(track, length, old):
    valid = [x for x in track["test"] if HALF<=x<=length-HALF
             and not hit(track["train"],x,2*HALF+SHIFT)
             and not hit(track["kept_val"],x,2*HALF)]
    yield "fold", valid
    yield "old_short", [x for x in valid if not hit(old,x,HALF+QUERY)]
    yield "old_extended", [x for x in valid if not hit(old,x,2*HALF)]


def run(regions, refs, hg38, mm10, base, external, coordinates, out):
    check(coordinates, COORDS, "sha256")
    old, fresh = defaultdict(list), defaultdict(list)
    for path, digest in [(base,COHORT),(external,EXTERNAL)]:
        check(path,digest,"sha256")
        for r in history(path,("species","chrom","start")):
            old[r["species"],r["chrom"]].append(int(r["start"])+QUERY)
    for r in rows(coordinates):
        fresh[r["species"],r["chrom"]].append(int(r["start"])+QUERY)
    result = []
    for sp, build in [("human",hg38),("mouse",mm10)]:
        name, _, ref, anno = GENOMES[sp]
        check(build, ref)
        sizes = {r.id:len(r) for r in SeqIO.parse(str(build),"twobit")}
        path = refs/(name+".refseq.gz")
        check(path, anno)
        by = folds(regions/("sequences_"+sp+".bed.gz"), sp)
        tx = {sp:curated(path,sp)}
        broad = defaultdict(list)
        for symbol in tx[sp]:
            point = promoter((sp,symbol,None,None,None), tx)
            if point:
                broad[point["chrom"]].append(point["start"]+QUERY)
        for c in sorted(broad):
            if c not in sizes or c not in by or not set(fresh[sp,c])<=set(broad[c]):
                raise ValueError("Inconsistent chromosome or candidates")
            for policy, xs in available(by[c],sizes[c],sorted(old[sp,c])):
                n,cap,covered,locations,promoter_cap = count(xs,broad[c])
                _,_,new,_,new_cap = count(xs,fresh[sp,c])
                result.append(dict(species=sp,chrom=c,policy=policy,valid=n,packed=cap,genes=len(broad[c]),
                                   covered=covered,occupied=locations,promoter_cap=promoter_cap,
                                   candidates=len(fresh[sp,c]),eligible=new,candidate_cap=new_cap))
        if not {c for s,c in fresh if s==sp} <= set(broad):
            raise ValueError("Lost chromosome")
    out.mkdir()
    print("by chromosome",write(out/"chromosomes.tsv",result))
    summary = []
    for sp, policy in sorted({(r["species"],r["policy"]) for r in result}):
        tab = [r for r in result if (r["species"],r["policy"])==(sp,policy)]
        summary.append(dict(species=sp,policy=policy,**{k:sum(r[k] for r in tab) for k in list(tab[0])[3:]}))
    print("bounds",write(out/"bounds.tsv",summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("regions","refs","hg38","mm10","base","external","coordinates","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
