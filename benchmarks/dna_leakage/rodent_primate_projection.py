"""Audit contacts with earlier assemblies before any rat/macaque response is read."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
from pathlib import Path

from intergenic_bridges import read
from intergenic_history import ARCHIVE, records
from intergenic_repeats import write
from intervention import verified
from rodent_primate_intervals import WIDTH, connect
from synteny_capacity import blocks
from tissue_data import check
from windows import Components
from zsv import save

CHAINS={
    ("rat","mouse"):("rn6ToMm10.over.chain.gz","8ded6a7974eeb3373add8fad54ecaeb9"),
    ("rat","mm39"):("rn6ToMm39.over.chain.gz","05d9a0736f118c1313d41921787c76d1"),
    ("rat","human"):("rn6ToHg38.over.chain.gz","9355b04ff77fb3b8f843ba35697db2fb"),
    ("macaque","mouse"):("rheMac8ToMm10.over.chain.gz","6b16b4768c63532ba8373008589a938e"),
    ("macaque","human"):("rheMac8ToHg38.over.chain.gz","cfbd6b1f96159723d00deee855af738c")}
TARGETS=("human","mouse","mm39")
PANEL="9e05537d8b1c22ab33b45608e7bd3ea97bbd75b70992fd89938abf132a96288f"


def project(data,side,stream,lengths,other,*,sides=("rat","macaque")):
    """Report even one-base contacts. Express offsets relative to the first assembly."""
    if len(sides)!=2 or len(set(sides))!=2 or side not in sides:
        raise ValueError("Invalid projection side")
    points=defaultdict(list)
    for i,r in enumerate(data):
        points[r[side]].append((int(r["start_"+side]),i))
    for group in points.values():
        group.sort()
    for c,b in blocks(stream,lengths,other,min_width=1):
        a=points.get(c)
        if not a:
            continue
        lo=bisect_left(a,(b.left-WIDTH+1,))
        hi=bisect_left(a,(b.right,))
        for x,i in a[lo:hi]:
            left,right=max(x,b.left),min(x+WIDTH,b.right)
            start=b.start+(b.right-right if b.reverse else left-b.left)
            flipped=side==sides[1] and bool(int(data[i]["reverse"]))
            offset=x+WIDTH-right if flipped else left-x
            yield i,(b.target,start,right-left,offset,b.reverse^flipped,side,b.parent)


def history_index(history):
    intervals=defaultdict(list)
    for _,_,sp,c,x,_,s in history:
        # intergenic_history.records leaves assembly and chromosome as bytes.
        # Convert both at this boundary so chromosome lookups cannot silently miss.
        sp=sp.decode("ascii") if isinstance(sp,bytes) else sp
        c=c.decode("ascii") if isinstance(c,bytes) else c
        if sp not in TARGETS or not isinstance(c,str) or not c or x<0 or not s or s!=s.strip():
            raise ValueError("Unexpected historical interval")
        intervals[sp,c].append((x,x+len(s)))
    if {sp for sp,c in intervals}!=set(TARGETS):
        raise ValueError("Missing historical assembly")
    return {k:(sorted(x for x,y in a),sorted(y for x,y in a)) for k,a in intervals.items()}


def classify(sp,hits,index):
    # A full direct projection is needed from at least one member. The panel's
    # reciprocal alignment provides the other member's coordinate system.
    placements=set()
    full=False
    contact=False
    parents=defaultdict(set)
    for chrom,start,size,offset,reverse,side,parent in hits:
        a,b=index.get((sp,chrom),((),()))
        if bisect_left(a,start+size)>bisect_right(b,start):
            contact=True
        left=start-(WIDTH-offset-size if reverse else offset)
        placements.add((chrom,left,reverse))
        full |= size==WIDTH
        parents[side].add(parent)
    if not hits:
        return "missing",contact
    if len(placements)>1 or any(len(ids)>1 for ids in parents.values()):
        return "ambiguous",contact
    return ("complete" if full else "partial"),contact


def audit(data,tracks,index):
    graph=Components(range(len(data)))
    for i,r in enumerate(data):
        graph.link(i,int(r["joint"]))
    spans=defaultdict(list)
    rows=[]
    for i in range(len(data)):
        row=dict(pair=i)
        for sp in TARGETS:
            hits=tracks.get((i,sp),[])
            state,contact=classify(sp,hits,index)
            row[sp]=state
            row[sp+"_contact"]=int(contact)
            for chrom,start,size,*_ in hits:
                spans[sp,chrom].append((start,start+size,i))
        rows.append(row)
    for intervals in spans.values():
        end=-1
        for x,y,i in sorted(intervals):
            if x<end:
                graph.link(i,owner)
            if y>end:
                owner,end=i,y
    bad=set()
    seen=set()
    for i,r in enumerate(rows):
        g=r["group"]=graph.find(i)
        if any(r[sp]!="complete" for sp in TARGETS):
            bad.add(g)
        if any(r[sp+"_contact"] for sp in TARGETS):
            seen.add(g)
    for r in rows:
        g=r["group"]
        r.update(uncertain_group=int(g in bad),history_group=int(g in seen),
                 coordinate_pass=int(g not in seen and g not in bad))
    return rows


def summary(rows):
    for sp in TARGETS:
        counts=Counter(r[sp] for r in rows)
        yield dict(assembly=sp,**{k:counts[k] for k in ("complete","partial","ambiguous","missing")},
                   historical=sum(r[sp+"_contact"] for r in rows))


def run(sources,intervals,archive,out):
    measure(sources,intervals,archive,out,("rat","macaque"),PANEL,CHAINS)


def measure(sources,intervals,archive,out,sides,panel,chains):
    if out.exists():
        raise FileExistsError(out)
    info,_=verified(intervals)
    if info["candidates"]!=panel or info["width"]!=WIDTH:
        raise ValueError("Changed reciprocal panel")
    data=read(intervals/"candidates.tsv",panel)
    for r in data:
        for k in ("start_"+sides[0],"start_"+sides[1],"forward","back","joint"):
            r[k]=int(r[k])
    if (list(range(len(data)))!=[int(r["pair"]) for r in data] or
            connect(data,"joint",sides)!=[r["joint"] for r in data]):
        raise ValueError("Unexpected ordering or grouping")
    with gzip.open(archive,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE:
            raise ValueError("Changed historical archive")
    index=history_index(records(archive))
    lengths=defaultdict(dict)
    inventory={sp:sum(len(starts) for (a,c),(starts,_) in index.items() if a==sp) for sp in TARGETS}
    if inventory!={"human":71660,"mouse":22881,"mm39":1025}:
        raise ValueError(f"Historical inventory changed {inventory}")
    tracks=defaultdict(list)
    for (side,sp),(path,digest) in chains.items():
        check(sources/path,digest)
        with gzip.open(sources/path,"rt",encoding="ascii") as f:
            for i,hit in project(data,side,f,lengths[side],lengths[sp],sides=sides):
                tracks[i,sp].append(hit)
        print(path,"checked",flush=True)
    rows=audit(data,tracks,index)
    good=[r for r in rows if r["coordinate_pass"]]
    groups=len({r["group"] for r in good})
    out.mkdir()
    save(out,list(summary(rows)),candidates=panel,history=ARCHIVE,inventory=inventory,chains=dict(chains.values()),
         details=write(out/"pairs.tsv",rows),groups=len({r["group"] for r in rows}),
         passing_pairs=len(good),passing_groups=groups,capacity_possible=groups>=239,
         note="Coordinate upper bound. Reconcile all group edges and exclusions with the sequence screen before allocation.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sources","intervals","archive","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
