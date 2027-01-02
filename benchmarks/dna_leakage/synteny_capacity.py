"""Label-free feasibility of a separate human/mouse intergenic transfer panel."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
from pathlib import Path
from typing import NamedTuple

from profile_panel import sha
from tissue_data import check
from zsv import save

INPUTS={
    "hg38ToMm10.over.chain.gz":"5493fa0c90d5bf56ea64a2787ebafbc49f7fc33b682b6db17b6d3a4bcb939339",
    "mm10ToHg38.over.chain.gz":"78368ce28c5ccb0006b34889d652f4148b3900ac6805cd515d23b00c9773940e",
    "hg38.refseq.gz":"67090326b606658bdabdfe5f8dcb97b7943ac802c7945399522be7174ec021ca",
    "mm10.refseq.gz":"31b4c77f90b3cd0f9bc694996a97fc0c2eaa237d386263157c8a7f6fa2a9e291",
}
WIDTH=300
BUFFER=5000
CHROMS=({f"chr{i}" for i in range(1,22)},{f"chr{i}" for i in range(1,20)})


class Block(NamedTuple):
    left:int
    right:int
    target:str
    start:int
    reverse:bool
    parent:int

    def project(self,x):
        if not self.left<=x<=self.right-WIDTH:
            raise ValueError("Query crosses block boundary")
        return self.start+(self.right-x-WIDTH if self.reverse else x-self.left)


def blocks(stream,lengths,other,*,min_width=WIDTH):
    """Walk both coordinates, retaining all alternative placements of sufficient length."""
    opened=False
    for line in stream:
        if line.startswith("chain "):
            if opened:
                raise ValueError("Unterminated chain")
            _,_,c,n,strand,x,end,t,m,s,y,stop,parent=line.split()
            n,x,end,m,y,stop,parent=map(int,(n,x,end,m,y,stop,parent))
            if strand!="+" or s not in ("+","-") or not (0<=x<end<=n and 0<=y<stop<=m):
                raise ValueError("Invalid chain bounds")
            if lengths.setdefault(c,n)!=n or other.setdefault(t,m)!=m:
                raise ValueError("Inconsistent build")
            opened=True
            continue
        fields=line.split()
        if not fields:
            continue
        if not opened or len(fields) not in (1,3):
            raise ValueError("Invalid block")
        size=int(fields[0])
        if size<=0:
            raise ValueError("Empty segment")
        if size>=min_width:
            yield c,Block(x,x+size,t,m-y-size if s=="-" else y,s=="-",parent)
        x+=size
        y+=size
        if len(fields)==1:
            if x!=end or y!=stop:
                raise ValueError("Truncated or inconsistent chain")
            opened=False
        else:
            dx,dy=int(fields[1]),int(fields[2])
            if min(dx,dy)<0:
                raise ValueError("Negative gap")
            x+=dx
            y+=dy
    if opened:
        raise ValueError("Truncated chain")


class Index:
    def __init__(self,items):
        self.items=sorted(items)
        if any(r.right-r.left<WIDTH for r in self.items):
            raise ValueError("Short block in query index")
        self.starts=[r.left for r in self.items]
        self.ends=sorted(r.right for r in self.items)
        self.longest=[]
        best=None
        for r in self.items:
            if best is None or best.right<r.right:
                best=r
            self.longest.append(best)

    def unique(self,x):
        # Among blocks that have started, exactly one must reach the entire query.
        i=bisect_right(self.starts,x)
        if i-bisect_left(self.ends,x+WIDTH)!=1:
            return None
        return self.longest[i-1]


def index(path,lengths,other,keep):
    data=defaultdict(list)
    with gzip.open(path,"rt",encoding="ascii") as f:
        for chrom,r in blocks(f,lengths,other):
            if chrom in keep:
                data[chrom].append(r)
    return {c:Index(data[c]) for c in keep}


def genes(path,keep):
    spans=defaultdict(list)
    with gzip.open(path,"rt") as f:
        for line in f:
            a=line.split("\t")
            if a[2] in keep:
                spans[a[2]].append((int(a[4]),int(a[5])))
    if set(spans)!=keep:
        raise ValueError("Missing chromosome annotation")
    return {c:(sorted(a for a,b in v),sorted(b for a,b in v)) for c,v in spans.items()}


def clear(starts,ends,length,x,width):
    left=x-(width-WIDTH)//2
    right=left+width
    return (0<=left and right<=length and
            bisect_left(starts,right+BUFFER)==bisect_right(ends,left-BUFFER))


def candidates(src,dst,sizes,spans,counters):
    for c in sorted(src):
        for r in src[c].items:
            counters["blocks"]+=1
            x=(r.left+r.right-WIDTH)//2
            t=r.target
            if t not in dst:
                continue
            counters["autosomes"]+=1
            if src[c].unique(x)!=r:
                continue
            counters["unique_forward"]+=1
            y=r.project(x)
            back=dst[t].unique(y)
            if back is None or back.target!=c or back.reverse!=r.reverse or back.project(y)!=x:
                continue
            counters["reciprocal"]+=1
            def admissible(width):
                return all(clear(*spans[i][chrom],sizes[i][chrom],start,width)
                           for i,(chrom,start) in enumerate(((c,x),(t,y))))
            if not admissible(WIDTH):
                continue
            counters["intergenic"]+=1
            yield c,x,t,y,int(r.reverse),r.parent,back.parent,int(admissible(2114))


def components(rows,width,parents=False):
    """Merge related windows transitively, using strict interval overlap or shared chains."""
    links=list(range(len(rows)))
    def find(i):
        while links[i]!=i:
            links[i]=links[links[i]]
            i=links[i]
        return i
    for side in (0,1):
        previous=None
        data=[(r[5+side] if parents else r[2*side],r[2*side+1],i) for i,r in enumerate(rows)]
        for c,x,i in sorted(data):
            if previous is not None and c==previous[0] and (parents or x<previous[1]+width):
                links[find(i)]=find(previous[2])
            previous=c,x,i
    return Counter(find(i) for i in range(len(rows)))


def run(chains,annotations,out):
    if out.exists():
        raise FileExistsError(out)
    paths=[(chains if ".chain." in f else annotations)/f for f in INPUTS]
    for p in paths:
        check(p,INPUTS[p.name],"sha256")
    sizes=({}, {})
    src=index(paths[0],*sizes,CHROMS[0])
    dst=index(paths[1],*sizes[::-1],CHROMS[1])
    spans=[genes(path,keep) for path,keep in zip(paths[2:],CHROMS)]
    counts=Counter()
    data=list(candidates(src,dst,sizes,spans,counts))
    if not data:
        raise ValueError("No compatible intervals")
    report=[]
    for width in (WIDTH,2114):
        rows=[r for r in data if width==WIDTH or r[-1]]
        regions=components(rows,width)
        parents=components(rows,width,True)
        report.append(dict(width=width,pairs=len(rows),reverse=sum(r[4] for r in rows),
                           spatial_groups=len(regions),largest_spatial=max(regions.values(),default=0),
                           human_chains=len({r[5] for r in rows}),mouse_chains=len({r[6] for r in rows}),
                           chain_groups=len(parents),largest_chain=max(parents.values(),default=0)))
    out.mkdir()
    with (out/"candidates.tsv").open("x",newline="") as f:
        f.write("human\tstart_h\tmouse\tstart_m\treverse\tforward\tback\tflanks\n")
        for r in data:
            f.write("\t".join(map(str,r))+"\n")
    save(out,report,counts=counts,inputs=INPUTS,buffer=BUFFER,windows=sha(out/"candidates.tsv"),
         note="Distinct questions and grouping rules. Only the central 300 bases are aligned. No assay data.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("chains","annotations","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
