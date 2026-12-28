"""Coordinate-only FOLD_1 exposure audit, never an assertion of pretraining isolation."""
import argparse
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
import csv
import gzip
from pathlib import Path
from frozen_tissue import COHORT,EXTERNAL,load
from tissue_data import GENOMES,check
from zsv import save

REGIONS={
    "human":"13724966c9378c2fd024c62e6bb72b94850e12d96d23a419f60040ae50b98ba3",
    "mouse":"197647b00a3cd1de5a1073837c8576faadd32c5d4e5280211b73561f37f8cea4",
}
HALF=524288
SCORE=98304
SHIFT=1024
QUERY=150


def hit(centers,x,radius):
    """For integer centers, touching half-open intervals are disjoint."""
    i=bisect_right(centers,x-radius)
    return i<len(centers) and centers[i]<x+radius


def folds(path,species):
    check(path,REGIONS[species],"sha256")
    by=defaultdict(lambda:defaultdict(list))
    with gzip.open(path,"rt") as f:
        for chrom,start,end,fold in csv.reader(f,delimiter="\t"):
            start,end=int(start),int(end)
            if start<0 or end-start!=2*SCORE or fold not in {f"fold{i}" for i in range(8)}:
                raise ValueError("Invalid fold file")
            key={"fold3":"val","fold4":"test"}.get(fold,"train")
            by[chrom][key].append(start+SCORE)
    for chrom,d in by.items():
        for key in ("train","val","test"):
            d[key].sort()
        d["kept_val"]=[x for x in d["val"] if not hit(d["train"],x,2*HALF)]
        d["kept_test"]=[x for x in d["test"] if not hit(d["train"],x,2*HALF)]
    return by


def status(x,track,length,history,ordinary):
    train=track["train"]
    tests=track["test"]
    d=SCORE-QUERY
    candidates=tests[bisect_left(tests,x-d):bisect_right(tests,x+d)]
    checks=[
        ("center_train",hit(train,x,HALF+QUERY)),
        ("input_train",hit(train,x,2*HALF)),
        ("input_train_shift",hit(train,x,2*HALF+SHIFT)),
        ("centered_bounds",HALF<=x<=length-HALF),
        ("test_target",bool(candidates)),
    ]
    criteria=[
        ("test_kept",lambda m:not hit(train,m,2*HALF)),
        ("train_buffer_clear",lambda m:not hit(train,m,2*HALF+SHIFT)),
        ("validation_clear",lambda m:not hit(track["kept_val"],m,2*HALF)),
        ("in_bounds",lambda m:HALF<=m<=length-HALF),
        ("ordinary_clear",lambda m:not hit(ordinary,m,2*HALF)),
        ("history_clear",lambda m:not hit(history,m,2*HALF)),
    ]
    survivors={}
    anchor={}
    for name,predicate in criteria:
        candidates=[m for m in candidates if predicate(m)]
        survivors[name]=bool(candidates)
        if name in ("in_bounds","ordinary_clear","history_clear"):
            anchor[name+"_anchor"]=min(candidates,key=lambda m:(abs(x-m),m)) if candidates else ""
    return {k:int(v) for k,v in (dict(checks)|survivors).items()}|anchor


def block_anchors(rows):
    """Quarantine connected overlaps spanning multiple supervised roles."""
    intervals=defaultdict(list)
    for r in rows:
        r.update(context_block="",mixed=0,isolated=0)
        if r["in_bounds"]:
            intervals[r["target"],r["chrom"]].append((r["in_bounds_anchor"],int(r["index"]),r))
    groups=[]
    for key in sorted(intervals):
        previous=None
        for x,i,r in sorted(intervals[key]):
            if previous is None or x-previous>=2*HALF:
                groups.append([])
            groups[-1].append(r)
            previous=x
    for i,group in enumerate(groups):
        mixed=len({r["role"] for r in group})>1
        for r in group:
            r.update(context_block=i,mixed=int(mixed),isolated=int(not mixed))
    return groups


def recheck(rows,details,regions):
    """Independent vectorized interval joins using starts and ends instead of midpoints."""
    import numpy as np
    raw=defaultdict(list)
    for sp in REGIONS:
        with gzip.open(regions/("sequences_"+sp+".bed.gz"),"rt") as f:
            for c,a,b,k in csv.reader(f,delimiter="\t"):
                raw[sp,c].append((int(a),int(b),int(k[4:])))
    by={key:np.asarray(data) for key,data in raw.items()}
    for r in details:
        origin=rows[r["index"]]
        table=by[r["target"],r["chrom"]]
        a,b,labels=table.T
        tr=(labels!=3)&(labels!=4)
        l=a-(HALF-SCORE)
        h=b+(HALF-SCORE)
        q=int(origin["start"])
        for name,pad in (("center_train",0),("input_train",HALF-QUERY),("input_train_shift",HALF-QUERY+SHIFT)):
            if np.any(tr&(l<q+300+pad)&(h>q-pad))!=r[name]:
                raise ValueError("Training overlap disagreement")
        eligible=(labels==4)&(a<=q)&(b>=q+300)
        if bool(eligible.any())!=r["test_target"]:
            raise ValueError("Test containment disagreement")
        for name,shift in (("test_kept",0),("train_buffer_clear",SHIFT)):
            good=any(not np.any(tr&(l<h[j]+shift)&(h>l[j]-shift)) for j in np.flatnonzero(eligible))
            if good!=r[name]:
                raise ValueError("Held-out interval disagreement")


def run(root,regions,hg38,mm10,out):
    from Bio import SeqIO
    rows,groups=load(root)
    history=defaultdict(list)
    for r in rows[:8500]:
        history[r["species"],r["chrom"]].append(int(r["start"])+QUERY)
    for xs in history.values():
        xs.sort()
    details=[]
    summary=[]
    intervals={}
    for target,build in [("human",hg38),("mouse",mm10)]:
        check(build,GENOMES[target][2])
        sizes={r.id:len(r) for r in SeqIO.parse(str(build),"twobit")}
        ref=folds(regions/("sequences_"+target+".bed.gz"),target)
        intervals[target]={key:sum(len(track[key]) for track in ref.values())
                           for key in ("train","val","test","kept_val","kept_test")}
        src="mouse" if target=="human" else "human"
        g=groups[src]
        ordinary=defaultdict(list)
        for key in ("val","test"):
            for i in g[key]:
                r=rows[i]
                ordinary[r["chrom"]].append(int(r["start"])+QUERY)
        for xs in ordinary.values():
            xs.sort()
        for role in ("val","test","zsv"):
            terms=Counter()
            for i in g[role]:
                r=rows[i]
                c=r["chrom"]
                if r["species"]!=target or c not in ref or c not in sizes:
                    raise ValueError("Missing or mismatched assembly")
                o=status(int(r["start"])+QUERY,ref[c],sizes[c],history[target,c],ordinary[c])
                if role!="zsv":
                    for k in ("ordinary_clear","history_clear","ordinary_clear_anchor","history_clear_anchor"):
                        o[k]=""
                terms.update({k:v for k,v in o.items() if not k.endswith("_anchor") and v!=""})
                details.append(dict(target=target,role=role,index=i,chrom=c,**o))
            summary.append(dict(target=target,role=role,n=len(g[role]),**{k:terms.get(k,"") for k in o if not k.endswith("_anchor")}))
    recheck(rows,details,regions)
    block_anchors(details)
    for record in summary:
        keep=[r for r in details if r["target"]==record["target"] and r["role"]==record["role"] and r["isolated"]]
        record.update(isolated=len(keep),independent_coordinates=len({r["context_block"] for r in keep}))
    out.mkdir()
    with (out/"anchors.tsv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=details[0],delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(details)
    save(out,summary,external=EXTERNAL,cohort=COHORT,regions=REGIONS,intervals=intervals,
         training_shift=SHIFT,input=2*HALF,score=2*SCORE,
         scope="Candidate anchors only. Teacher-specific and distillation exposure unverified. No model predictions.")
    print(intervals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","regions","hg38","mm10","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
