"""Independent cat-query placement on the full dog assembly for a coordinate check."""
import argparse
from collections import Counter
import gzip
import hashlib
from pathlib import Path
import re
import subprocess

from canine_references import BUILDS, SPECIES
from intervention import verified
from refit_ledger import require
from zsv import save

BINARY = "b6c81294dc0b68b2f54f8e2f6f3ad6be71a40bccc47a6e244ecebc73bae9501d"
FLAGS = ("-x","asm20","-c","-N","10","--secondary=yes","-I","8G","-K","400M","-t","6")
OP = re.compile(r"([1-9][0-9]*)([MID])")


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def spans(cigar):
    pos=q=t=0
    for m in OP.finditer(cigar):
        require(pos==m.start(),"Unparsed CIGAR operation")
        n=int(m[1])
        q+=n if m[2]!="D" else 0
        t+=n if m[2]!="I" else 0
        pos=m.end()
    require(pos==len(cigar) and min(q,t)>0,"Incomplete CIGAR")
    return q,t


def validate(line,cat,dog):
    fields=line.rstrip().split("\t")
    q,qn,qs,qe,strand,t,tn,ts,te,matches,length,mq=fields[:12]
    require(strand in ("+","-") and 0<=int(mq)<=255 and 0<=int(matches)<=int(length),
            "Invalid PAF fields")
    require(cat.get(q)==int(qn) and 0<=int(qs)<int(qe)<=int(qn)
            and dog.get(t)==int(tn) and 0<=int(ts)<int(te)<=int(tn),"Wrong reference axes")
    cg, = (v[5:] for v in fields[12:] if v.startswith("cg:Z:"))
    kind, = (v[5:] for v in fields[12:] if v.startswith("tp:A:"))
    require(kind in ("P","S","I","i"),"Unknown placement class")
    require(spans(cg)==(int(qe)-int(qs),int(te)-int(ts)),"Mismatched alignment spans")
    return kind,strand


def run(exe,refs,axes,out):
    info,table=verified(axes)
    require(info["commit"].startswith("c7b697d") and digest(exe)==BINARY and
            subprocess.check_output([exe,"--version"],text=True).strip()=="2.31-r1302",
            "Wrong coordinate inventory or mapper")
    fasta=[]
    sizes=[]
    for sp,(build,acc) in zip(SPECIES,BUILDS):
        path=refs/sp/f"{sp.capitalize()}.{build}.dna.toplevel.fa.gz"
        require(info["reference_hashes"][path.name]==digest(path),"Changed FASTA")
        fasta.append(path)
        sizes.append({r["chrom"]:int(r["bases"]) for r in table if r["species"]==sp and r["assembly"]==acc})
    require(sum(sizes[0].values())<8_000_000_000 and all(sizes),"Need one complete index")
    out.mkdir()
    target=out/"cat_to_dog.paf.gz"
    counts=Counter()
    with subprocess.Popen([exe,*FLAGS,*fasta],stdout=subprocess.PIPE) as p:
        with gzip.open(target,"wb",compresslevel=2) as g:
            for line in p.stdout:
                g.write(line)
        require(p.wait()==0,"Placement failed")
    with gzip.open(target,"rt") as g:
        for line in g:
            counts[validate(line,sizes[1],sizes[0])]+=1
    require(counts["P","+"] and counts["P","-"],"Missing primary orientations")
    rows=[dict(kind=k,strand=s,records=n) for (k,s),n in sorted(counts.items())]
    save(out,rows,axes=info["scores_sha256"],binary=BINARY,flags=FLAGS,sha256=digest(target),
         note="Cat query, dog target. Retain secondary and inverted records. Absence of a hit is inconclusive.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("exe","refs","axes","out"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
