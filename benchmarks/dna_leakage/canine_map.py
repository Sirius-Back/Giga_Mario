"""Measure one-way dog-reference MAF coverage without opening ATAC measurements."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import tarfile

from refit_ledger import require
from zsv import save

PREFIX = "clfa_ros_cfam_1.0.v.fcat_felis_catus_9.0.lastz_net"
SPECIES = ("canis_lupus_familiaris", "felis_catus")
AUTOSOMES = ({str(i) for i in range(1,39)}, set("A1 A2 A3 B1 B2 B3 B4 C1 C2 D1 D2 D3 D4 E1 E2 E3 F1 F2".split()))
WIDTHS = (300,2048,8192)
GAPS = re.compile(b"-+")
NONBASE = re.compile(b"[^ACGTacgt]+")


def intervals(x,y,pattern):
    """Report half-open ranges on the alignment axis, breaking on either row."""
    require(len(x)==len(y), "Different alignment lengths")
    pos=0
    for start,end in sorted(m.span() for seq in (x,y) for m in pattern.finditer(seq)):
        if start>pos:
            yield pos,start
        pos=max(pos,end)
    if pos<len(x):
        yield pos,len(x)


def spans(x,y,pattern):
    for start,end in intervals(x,y,pattern):
        yield end-start


def parse(data,sizes,*,coordinates=False):
    pair={}
    for line in data.splitlines():
        if line.startswith(b"a#"):
            if pair:
                require(set(pair)==set(SPECIES),"Incomplete pair")
                yield tuple(pair[k] for k in SPECIES)
                pair={}
        elif line.startswith(b"s "):
            _,src,start,n,strand,total,seq=line.split()
            sp,chrom=src.decode().split(".",1)
            require(sp in SPECIES and sp not in pair, "Unexpected species or duplicate row")
            start,n,total=map(int,(start,n,total))
            require(0<=start and n>0 and start+n<=total and strand in (b"+",b"-")
                    and len(seq)-seq.count(b"-")==n and sizes.setdefault((sp,chrom),total)==total,
                    "Invalid chromosome coordinates or ungapped size")
            pair[sp]=(chrom,seq,start,n,strand==b"-",total) if coordinates else (chrom,seq)
        else:
            require(not line.strip() or line.startswith((b"#",b" score=")), "Unexpected MAF format")
    if pair:
        require(set(pair)==set(SPECIES),"Incomplete final pair")
        yield tuple(pair[k] for k in SPECIES)


def stream(archive):
    base=PREFIX+"/"
    roster={}
    with tarfile.open(archive,mode="r|gz") as tar:
        for item in tar:
            if item.isdir():continue
            require(item.isfile() and item.name.startswith(base),"Unexpected archive member")
            name=item.name[len(base):]
            data=tar.extractfile(item).read()
            if name=="MD5SUM":
                require(not roster,"Duplicate manifest")
                lines=[line.split() for line in data.decode().splitlines()]
                roster={n:h for h,n in lines}
                require(len(roster)==len(lines)==11177,"Unexpected MAF inventory")
            elif name=="README."+PREFIX:
                require(b"Dog was used as the reference species" in data and b"Release 106" in data,
                        "Different alignment origin")
            elif name!="README.maf":
                require(name.endswith(".maf") and name in roster and
                        hashlib.md5(data).hexdigest()==roster.pop(name),"Unverified MAF member")
                yield data
    require(not roster,"Missing MAF members")


def run(archive,out):
    sizes,counts={},Counter()
    files=blocks=auto=0
    for data in stream(archive):
        files+=1
        for (c,x),(k,y) in parse(data,sizes):
            blocks+=1
            if c not in AUTOSOMES[0] or k not in AUTOSOMES[1]:continue
            auto+=1
            for rule,pattern in (("gap_free",GAPS),("acgt",NONBASE)):
                for n in spans(x,y,pattern):
                    for w in WIDTHS:
                        if n<w:break
                        counts[rule,w,"spans"]+=1
                        counts[rule,w,"tiles"]+=n//w
        if files%1000==0:print(files,blocks,flush=True)
    require(files==11177 and auto>0,"Incomplete scan")
    for sp,chroms in zip(SPECIES,AUTOSOMES):
        require(all((sp,c) in sizes for c in chroms),"Missing autosome")
    rows=[dict(rule=rule,width=w,spans=counts[rule,w,"spans"],tiles=counts[rule,w,"tiles"])
          for rule in ("gap_free","acgt") for w in WIDTHS]
    out.mkdir()
    save(out,rows,files=files,blocks=blocks,autosomal=auto,
         lengths={sp+"."+c:v for (sp,c),v in sorted(sizes.items())},
         note="Ensembl 113 distribution of release 106, dog reference only. Counts allow duplicated loci. No independence claim.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    run(args.archive,args.out)
