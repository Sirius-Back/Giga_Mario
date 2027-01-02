"""Strict reciprocal interval audit of the existing 300 bp supervised inputs."""
import argparse
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
from frozen_tissue import COHORT,EXTERNAL
from intervention import verified
from tissue_data import RC,check

CHAINS={'hg19ToHg38.over.chain.gz': '3830230bea2d5850e61b088edb25ec667eeb08df555a53ec3ac25c2a3542302d', 'hg38ToHg19.over.chain.gz': '14a712e8e147d9fc8e9d87d51977b46f6f8ddb93efbe5d0843d86b6205f587b1', 'mm10ToMm9.over.chain.gz': '4c69dc674336e86ffdf16a47e1f924f41960f9ad05c54596662d1f6814bb62db', 'mm9ToMm10.over.chain.gz': '3368aa2ad89cfdb2c4afa3ef7e8fda9eaa15a385ae92b0516a9f6d60f40aeafc'}
BUILDS={"human":("hg38","hg19"),"mouse":("mm10","mm9")}


def segments(lines):
    active=False
    for line in lines:
        fields=line.split()
        if not fields:
            continue
        if fields[0]=="chain":
            if active or len(fields)!=13 or fields[4]!="+" or fields[9] not in ("+","-"):
                raise ValueError("Invalid chain header")
            src,tgt,rev=fields[2],fields[7],fields[9]=="-"
            n,m=int(fields[3]),int(fields[8])
            x,end,y,stop=map(int,(fields[5],fields[6],fields[10],fields[11]))
            if not (0<=x<end<=n and 0<=y<stop<=m):
                raise ValueError("Out of range")
            active=True
            continue
        if not active or len(fields) not in (1,3):
            raise ValueError("Invalid chain block")
        size=int(fields[0])
        if size<=0 or x+size>end or y+size>stop:
            raise ValueError("Invalid aligned length")
        yield src,x,x+size,tgt,(m-y-size if rev else y),rev
        x+=size
        y+=size
        if len(fields)==1:
            if x!=end or y!=stop:
                raise ValueError("Incomplete chain")
            active=False
        else:
            dx,dy=map(int,fields[1:])
            if min(dx,dy)<0:
                raise ValueError("Negative gap")
            x+=dx
            y+=dy
    if active:
        raise ValueError("Truncated chain")


def project(queries,lines):
    """Reject partial alternate mappings too. Coordinates are zero-based and half-open."""
    bychrom=defaultdict(list)
    for i,(chrom,start,end) in enumerate(queries):
        if not 0<=start<end:
            raise ValueError("Invalid query")
        bychrom[chrom].append((start,end,i))
    indexes={}
    for chrom,q in bychrom.items():
        q.sort()
        indexes[chrom]=([v[0] for v in q],max(b-a for a,b,i in q))
    hits=[[] for q in queries]
    for chrom,a,b,target,t,rev in segments(lines):
        if chrom not in indexes:
            continue
        starts,width=indexes[chrom]
        for x,y,i in bychrom[chrom][bisect_right(starts,a-width):bisect_left(starts,b)]:
            if y<=a:
                continue
            if x<a or y>b:
                hits[i].append("split")
            elif target!=chrom:
                hits[i].append("other_chrom")
            else:
                z=t+(b-y if rev else x-a)
                hits[i].append((target,z,z+y-x,rev))
    return ["unmapped" if not h else "multiple_blocks" if len(h)>1 else h[0] for h in hits]


def reciprocal(queries,forward,inverse):
    results=project(queries,forward)
    ids=[i for i,h in enumerate(results) if isinstance(h,tuple)]
    backward=project([results[i][:3] for i in ids],inverse)
    for i,h in zip(ids,backward,strict=True):
        if h!=(*queries[i],results[i][3]):
            results[i]="nonreciprocal"
    return results


def orient(seq,strand,rev):
    if strand not in ("+","-"):
        raise ValueError("Invalid strand")
    return seq.translate(RC)[::-1] if (strand=="-")!=rev else seq


def run(root,builds,out,sequence=False):
    a,old=verified(root.parent/"20261228_v06/panels")
    b,extra=verified(root/"external")
    if (a["scores_sha256"],b["scores_sha256"])!=(COHORT,EXTERNAL):
        raise ValueError("Unexpected panel")
    rows=old+extra
    digest={}
    data=[]
    for sp,(current,prior) in BUILDS.items():
        def chain(x,y):
            name=x+"To"+y.capitalize()+".over.chain.gz"
            check(builds/name,CHAINS[name],"sha256")
            return gzip.open(builds/name,"rt")
        ids=[i for i,r in enumerate(rows) if r["species"]==sp]
        queries=[(rows[i]["chrom"],int(rows[i]["start"]),int(rows[i]["start"])+300) for i in ids]
        with chain(current,prior) as forward,chain(prior,current) as inverse:
            hits=reciprocal(queries,forward,inverse)
        if sequence:
            from Bio import SeqIO
            path=builds/(prior+".2bit")
            pin=(builds.parent/(prior+".sha256")).read_text().split()[0]
            check(path,pin,"sha256")
            digest[prior]=pin
            genome=SeqIO.to_dict(SeqIO.parse(str(path),"twobit"))
        for i,h in zip(ids,hits,strict=True):
            r=rows[i]
            rec=dict(index=i,species=sp,role=r.get("role","external"),block=r["block"],
                     chrom=r["chrom"],start=r["start"],build=prior,position="",reverse="",status="")
            if isinstance(h,str):
                rec["status"]=h
            else:
                chrom,x,y,rev=h
                rec.update(position=x,reverse=int(rev),status="coordinates_only")
                if sequence:
                    seq=str(genome[chrom].seq[x:y]).upper()
                    rec["status"]="identical" if orient(seq,r["strand"],rev)==r["dna"] else "changed"
            data.append(rec)
    if len(data)!=len(rows):
        raise ValueError("Missing species")
    seen={}
    for rec in sorted((r for r in data if r["position"]!=""),key=lambda r:r["position"]):
        k=rec["species"],rec["chrom"]
        if k in seen and rec["position"]<seen[k]["position"]+300:
            rec["status"]=seen[k]["status"]="overlap"
        seen[k]=rec
    counts=Counter((r["species"],r["role"],r["status"]) for r in data)
    out.mkdir()
    with (out/"intervals.tsv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=data[0],delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(data,key=lambda r:r["index"]))
    with (out/"counts.tsv").open("w",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["species","role","status","n"])
        w.writerows((*k,n) for k,n in sorted(counts.items()))
    (out/"inputs.json").write_text(json.dumps(dict(old=COHORT,external=EXTERNAL,chains=CHAINS,
                                                  builds=digest,sequence=sequence),indent=2))
    print(Counter(r["status"] for r in data))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","builds","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--sequence",action="store_true")
    run(**vars(p.parse_args()))
