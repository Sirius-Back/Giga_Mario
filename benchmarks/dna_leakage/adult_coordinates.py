"""Audit the adult mouse accessibility matrix before any cross-assembly comparison."""
import argparse
from bisect import bisect_right
from collections import defaultdict, Counter
import gzip
import hashlib
from pathlib import Path
import re
import zipfile

import numpy as np
from zsv import save

DIGEST={
    "ATACseq_Matrix.zip":"80f4d6ae03b84bbc018b1a3e6c3f117c4b41c285104cba6726fd6413875e1e2f",
    "mm9.chrom.sizes":"5737a0a2a5eb712bba0e33565e8d6f2c68c9b89bcfa992dc22da0c8def5e8dce",
    "mm10.chrom.sizes":"55463d59f400b2c8260d100f4b521800ee773fa9711fe3f6dad9c7887db2574f",
    "mm39.chrom.sizes":"acd0edeab2409fe5e112444846dd89c4f8873df1f8ee4ca616aed6cf75be2a05",
    "mm9ToMm10.over.chain.gz":"3368aa2ad89cfdb2c4afa3ef7e8fda9eaa15a385ae92b0516a9f6d60f40aeafc",
    "mm10ToMm9.over.chain.gz":"4c69dc674336e86ffdf16a47e1f924f41960f9ad05c54596662d1f6814bb62db",
}


def index(lines):
    blocks=defaultdict(list)
    active=False
    for line in lines:
        v=line.split()
        if not v:
            continue
        if v[0]=="chain":
            if active or v[4]!="+" or v[9] not in ("+","-"):
                raise ValueError("Invalid chain header")
            src,t,te,dst,length,strand,q,qe=v[2],int(v[5]),int(v[6]),v[7],int(v[8]),v[9],int(v[10]),int(v[11])
            active=True
            continue
        if not active or len(v) not in (1,3):
            raise ValueError("Invalid block")
        n=int(v[0])
        blocks[src].append((t,t+n,dst,length,strand,q))
        t+=n
        q+=n
        if len(v)==3:
            t+=int(v[1])
            q+=int(v[2])
        else:
            if (t,q)!=(te,qe):
                raise ValueError("Incomplete chain")
            active=False
    if active:
        raise ValueError("Truncated chain")
    result={}
    for c,values in blocks.items():
        values.sort()
        result[c]=([v[0] for v in values],np.maximum.accumulate([v[1] for v in values]),values)
    return result


def translate(idx,loc):
    c,l,r=loc
    if l<0 or l>=r:
        raise ValueError("Bad interval")
    if c not in idx:
        return None
    starts,maxend,blocks=idx[c]
    hits=[]
    j=bisect_right(starts,r-1)-1
    while j>=0 and maxend[j]>l:
        a,b,d,size,s,q=blocks[j]
        if b>l:
            if l<a or r>b:
                return None
            x,y=q+l-a,q+r-a
            hits.append(((d,x,y) if s=="+" else (d,size-y,size-x),s))
        j-=1
    return hits[0] if len(hits)==1 else None


def reciprocal(fw,rv,loc):
    hit=translate(fw,loc)
    if hit is None:
        return "forward",None
    lifted,s=hit
    if translate(rv,lifted)!=(loc,s):
        return "reverse",None
    if lifted[0]!=loc[0]:
        return "chromosome",None
    if not re.fullmatch(r"chr([1-9]|1[0-9])",loc[0]):
        return "non_autosome",None
    return "retained",lifted


def write_intervals(path,items):
    with path.open("w",encoding="ascii",newline="\n") as f:
        f.write("index\tchrom\tstart\tend\n")
        for r in items:
            f.write("\t".join(map(str,r))+"\n")


def run(root,out):
    for name,digest in DIGEST.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    sizes={}
    for g in ("mm9","mm10","mm39"):
        sizes[g]={c:int(n) for c,n in (s.split() for s in (root/(g+".chrom.sizes")).read_text().splitlines())}
    with gzip.open(root/"mm9ToMm10.over.chain.gz","rt") as f:
        fw=index(f)
    with gzip.open(root/"mm10ToMm9.over.chain.gz","rt") as f:
        rv=index(f)
    seen=set()
    bad=Counter()
    status=Counter()
    counts=[]
    retained=[]
    with zipfile.ZipFile(root/"ATACseq_Matrix.zip") as arc:
        with arc.open("ATACseq_Matrix/chromatin.accessibility.raw.count.txt") as f:
            header=f.readline().decode().strip().split("\t")
            cols=[(i,x) for i,x in enumerate(header) if re.search("Stomach|Kidney|Liver|Lung",x)
                  and not x.startswith("D0")]
            for b in f:
                v=b.rstrip().split(b"\t")
                c,l,r=v[0].decode().rsplit("_",2)
                loc=c,int(l),int(r)
                if len(v)!=len(header) or loc in seen:
                    raise ValueError("Repeated key or wrong width")
                seen.add(loc)
                for g,s in sizes.items():
                    bad[g]+=int(c not in s or int(r)>s[c])
                reason,dst=reciprocal(fw,rv,loc)
                status[reason]+=1
                if dst is not None:
                    if not (0<=dst[1]<dst[2]<=sizes["mm10"][dst[0]]):
                        raise ValueError("Invalid destination")
                    retained.append((len(counts),*dst))
                counts.append([int(v[i]) for i,k in cols])
    x=np.asarray(counts)
    if bad["mm9"] or x.min()<0 or len(cols)!=14 or len({v[1:] for v in retained})!=len(retained):
        raise ValueError("Reference or sample mismatch")
    rows=[]
    for i in range(0,len(cols),2):
        name=cols[i][1].rsplit("_",1)[0]
        if [cols[j][1] for j in (i,i+1)]!=[name+"_Rep1",name+"_Rep2"]:
            raise ValueError("Replicate mismatch")
        for group,idx in [("all",slice(None)),("retained",[v[0] for v in retained])]:
            corr=np.corrcoef(np.log1p(x[idx,i:i+2]).T)[0,1]
            rows.append(dict(sample=name,subset=group,log1p_pearson=f"{corr:.10f}"))
    out.mkdir()
    write_intervals(out/"intervals.tsv",retained)
    save(out,rows,inputs=DIGEST,out_of_bounds=dict(bad),status=dict(status),intervals=len(seen),
         columns=len(header)-1,assumption="mm9, zero-based half-open",
         mapped_sha256=hashlib.sha256((out/"intervals.tsv").read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
