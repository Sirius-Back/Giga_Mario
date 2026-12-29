"""Label-free quarantine of reciprocal intergenic candidates against four historical inventories."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from pathlib import Path
import re

from tissue_data import GENOMES, check
from windows import Components
from zsv import save

CANDIDATES="074fd55ea464e4b7b9c3883ffa489d94f8e67d72ef71b3a01c93dc167f9c8734"
SOURCES={
    "v04/windows":"636f9b33a9c76944f1125447ae04ebe18a6755ad103752078bee706a8005a964",
    "v05/map":"651cc8f3ff3612bc65fe3c6e256a94305fad0e838f30f00dc3666df244f119b4",
    "v06/tissue":"9e5fc972b73a8b0699ae911004d8df365f3ebe122df263962f668b867ff34547",
    "v08/candidates":"761005f3df1809b27b59ef70e3f6c9c57acb72c5d84d27ca3997381231bada8d",
}
RC=bytes.maketrans(b"ACGT",b"TGCA")
K=41


def rows(path,digest):
    check(path,digest,"sha256")
    with path.open(newline="") as f:
        yield from csv.DictReader(f,delimiter="\t")


def extract(root,candidates,archive):
    """Use only the reference sequence, soft mask and coordinates. Discard phenotypes."""
    from Bio import SeqIO
    genomes={}
    for sp,file in (("human","v04/ucsc/hg38.2bit"),("mouse","v06/input/mm10.2bit")):
        path=root/file
        check(path,GENOMES[sp][2])
        genomes[sp]=SeqIO.to_dict(SeqIO.parse(str(path),"twobit"))

    def get(sp,c,x,n):
        s=str(genomes[sp][c].seq[x:x+n])
        if x<0 or len(s)!=n:
            raise ValueError((sp,c,x,n))
        return s

    with archive.open("xb") as file, gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0,compresslevel=2) as f:
        def emit(*fields):
            f.write(("\t".join(map(str,fields))+"\n").encode("ascii"))

        for i,r in enumerate(rows(candidates,CANDIDATES)):
            n=2114 if int(r["flanks"]) else 300
            for sp,c,x,key in (("human","human","start_h","forward"),("mouse","mouse","start_m","back")):
                start=int(r[x])-(n-300)//2
                emit("pair",i,sp,r[c],start,r[key],get(sp,r[c],start,n))
        for source,digest in SOURCES.items():
            for i,r in enumerate(rows(root/source/"scores.tsv",digest)):
                if source=="v04/windows":
                    _,build,c,left,right,_=r["promoter_locus"].split(":")
                    if int(right)-int(left)!=299 or build not in ("GRCh38","GRCm39"):
                        raise ValueError(r["promoter_locus"])
                    sp="human" if build=="GRCh38" else "mm39"
                    c,x,s="chr"+c,int(left)-1,r["promoter"]
                else:
                    sp,c,x=r.get("species","human"),r["chrom"],int(r["start"])
                    if source=="v05/map":
                        s=get(sp,c,x,200)
                    else:
                        x-=1035
                        s=get(sp,c,x,2370)
                        center=s[1035:1335].upper().encode()
                        if r["dna"].upper().encode() not in (center,center.translate(RC)[::-1]):
                            raise ValueError((source,i))
                emit(source,i,sp,c,x,".",s)


def records(archive):
    with gzip.open(archive,"rb") as f:
        for line in f:
            kind,i,sp,c,x,key,s=line.rstrip(b"\n").split(b"\t")
            yield kind.decode(),int(i),sp,c,int(x),key,s


def words(s):
    for match in re.finditer(b"[ACGT]{41,}",s.upper()):
        seq=match[0]
        rev=seq.translate(RC)[::-1]
        end=len(seq)-K
        for j in range(end+1):
            yield min(seq[j:j+K],rev[end-j:end-j+K])


ARCHIVE="b5bd090e0f9677b59fc2fb28bdd93904f75e9f44ba707fa010fb1f63771f99cd"


def screen(stream,width):
    coords=defaultdict(list)
    seqs=defaultdict(list)
    parents=defaultdict(list)
    history=defaultdict(list)
    for kind,i,sp,c,x,key,s in stream():
        if kind!="pair":
            history[sp,c].append((x,x+len(s)))
            continue
        if len(s)<width:
            continue
        offset=(len(s)-width)//2
        coords[sp,c].append((x+offset,i))
        parents[sp,key].append(i)
        seqs[i].append(s[offset:offset+width])
    if not seqs or any(len(v)!=2 for v in seqs.values()):
        raise ValueError("Incomplete pairs")
    local=Components(seqs)
    overlap=set()
    for locus,positions in coords.items():
        starts,ends=[],[]
        for a,b in sorted(history[locus]):
            starts.append(a)
            ends.append(max(ends[-1] if ends else 0,b))
        prev=None
        for x,i in sorted(positions):
            k=bisect_left(starts,x+width)
            if k and ends[k-1]>x:
                overlap.add(i)
            if prev and x<prev[0]+width:
                local.link(prev[1],i)
            prev=x,i
    owner={}
    ambiguous=set()
    masked={}
    related=set()
    for i,both in seqs.items():
        if any(set(s.upper())-set(b"ACGT") for s in both):
            ambiguous.add(i)
        masked[i]=sum(sum(97<=x<=122 for x in s) for s in both)
        for s in both:
            for word in words(s):
                j=owner.setdefault(word,i)
                if j!=i:
                    related.update((i,j))
                    local.link(j,i)

    hits=defaultdict(set)
    for kind,_,_,_,_,_,s in stream():
        if kind!="pair":
            hits[kind].update(w for w in words(s) if w in owner)
    del owner
    contacts={name:set() for name in hits}
    for i,both in seqs.items():
        for s in both:
            keys=set(words(s))
            for name,h in hits.items():
                if not h.isdisjoint(keys):
                    contacts[name].add(i)
    historic=set().union(*contacts.values())
    blocked=historic|overlap|ambiguous
    coarse=Components(seqs)
    for i in seqs:
        coarse.link(i,local.find(i))
    for ids in parents.values():
        for j in ids[1:]:
            coarse.link(ids[0],j)
    def retained(uf):
        bad={uf.find(i) for i in blocked}
        return {i for i in seqs if uf.find(i) not in bad}
    fine,strict=retained(local),retained(coarse)
    assert strict<=fine
    details=[]
    for i in sorted(seqs):
        details.append(dict(width=width,pair=i,masked=masked[i],ambiguous=int(i in ambiguous),
                            overlap=int(i in overlap),shared=int(i in related),history=int(i in historic),
                            local=local.find(i),coarse=coarse.find(i),keep=int(i in fine),
                            keep_coarse=int(i in strict),
                            **{k[:3]:int(i in ids) for k,ids in sorted(contacts.items())}))
    a=Counter(local.find(i) for i in fine)
    b=Counter(coarse.find(i) for i in strict)
    summary=dict(width=width,pairs=len(seqs),ambiguous=len(ambiguous),overlap=len(overlap),
                 shared=len(related),history=len(historic),blocked=len(blocked),
                 kept=len(fine),groups=len(a),largest=max(a.values(),default=0),
                 coarse_kept=len(strict),coarse_groups=len(b),coarse_max=max(b.values(),default=0),
                 **{k[:3]:len(ids) for k,ids in sorted(contacts.items())})
    return summary,details


def audit(archive,out):
    if out.exists():
        raise FileExistsError(out)
    with gzip.open(archive,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE:
            raise ValueError("Unverified coordinates or reference bases")
    report=[]
    out.mkdir()
    with (out/"quarantine.tsv").open("x",newline="") as f:
        for width in (300,2114):
            summary,details=screen(lambda:records(archive),width)
            print(summary,flush=True)
            report.append(summary)
            writer=csv.DictWriter(f,fieldnames=list(details[0]),delimiter="\t",lineterminator="\n")
            if width==300:
                writer.writeheader()
            writer.writerows(details)
    save(out,report,inputs=SOURCES,candidates=CANDIDATES,archive=ARCHIVE,k=K,
         quarantine=hashlib.sha256((out/"quarantine.tsv").read_bytes()).hexdigest(),
         note="Separate width scenarios. No shifts. History includes a 2370-base tissue envelope. "
              "GRCm39 screened by sequence only. No inference of family or assay independence.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for cmd,fields in (("extract",("root","candidates","archive")),("audit",("archive","out"))):
        s=sub.add_parser(cmd)
        for field in fields:
            s.add_argument("--"+field,type=Path,required=True)
    args=vars(p.parse_args())
    {"extract":extract,"audit":audit}[args.pop("action")](**args)
