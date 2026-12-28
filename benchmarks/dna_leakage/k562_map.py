"""Map a label-blind sample of K562 inserts to primary hg38 chromosomes."""
import argparse
from collections import defaultdict, Counter
import csv
import hashlib
from pathlib import Path
import random

from zsv import save

MPRA="90648d6f73fdd30f25af47d3873b476537077831cb83697650ada24ca537812d"
HG="dcc3ea27079aa6dc3f9deccd7275e0f8"
RC=bytes.maketrans(b"ACGT",b"TGCA")


def inserts(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=MPRA:
        raise ValueError("MPRA digest")
    rows={}
    with path.open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["rev"]!="0":
                continue
            key=r["seq_id"]
            s=r["seq"][15:-15].upper().encode()
            if key in rows or len(s)!=200:
                raise ValueError("Unexpected library")
            if not set(s)-set(b"ACGT"):
                rows[key]=s
    return rows


def locate(items,genome):
    import ahocorasick_rs as ac
    anchors=defaultdict(list)
    for k,s in items.items():
        for strand,x in (("+",s),("-",s.translate(RC)[::-1])):
            anchors[x[84:116]].append((k,strand,x))
    patterns=sorted(anchors)
    automaton=ac.BytesAhoCorasick(patterns)
    hits=defaultdict(set)
    for chrom,seq in genome:
        for idx,start,_ in automaton.find_matches_as_indexes(seq,overlapping=True):
            left=start-84
            if left<0:
                continue
            for key,strand,x in anchors[patterns[idx]]:
                if seq[left:left+200]==x:
                    hits[key].add((chrom,left,strand))
        print(chrom,len(hits),flush=True)
    return hits


def main():
    from Bio import SeqIO
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("mpra","genome","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    with a.genome.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!=HG:
            raise ValueError("Assembly digest")
    raw=inserts(a.mpra)
    sample=random.Random(1484).sample(sorted(raw),48000)
    items={k:raw[k] for k in sample}
    data=SeqIO.parse(a.genome,"twobit")
    names=[f"chr{i}" for i in list(range(1,23))+["X","Y"]]
    hits=locate(items,((c,bytes(data[c].seq).upper()) for c in names))
    rows=[]
    for k in sample:
        if len(hits[k])==1:
            c,i,strand=next(iter(hits[k]))
            rows.append(dict(id=k,chrom=c,start=i,strand=strand))
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out,rows,mpra=MPRA,hg38=HG,seed=1484,sampled=len(items),unique=len(rows),
         multiple=sum(len(hits[k])>1 for k in sample),absent=sum(not hits[k] for k in sample))


if __name__=="__main__":
    main()
