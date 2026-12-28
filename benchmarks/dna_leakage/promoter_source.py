"""Extract strand-specific promoter windows, verifying the pinned assembly and cDNA start."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path

from compara import locus, distinct_loci, keys
from intervention import verified
from zsv import save

GENOMES = {"homo_sapiens":("hg38","dcc3ea27079aa6dc3f9deccd7275e0f8"),
           "mus_musculus":("mm39","db2e9ace19fb84697ff1c5a4c709599d")}
CDNA = {"Homo_sapiens.GRCh38.cdna.all.fa.gz":"34f848e2dd9c2a4e30d6ff2c7918a3e06c51fe1716c1e955e71e0c36ce28d5ad",
        "Mus_musculus.GRCm39.cdna.all.fa.gz":"eafd274cdf83d440432ce6d2eccc34571b00cd966bcd5f84bd1fe17bbb8e54ae"}


def anchors(rows,root):
    from Bio.SeqIO.FastaIO import SimpleFastaParser
    want = {r["transcript"]:r["locus"] for r in rows}
    seq = {}
    for name,digest in CDNA.items():
        p = root/name
        with p.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError("cDNA archive")
        with gzip.open(p,"rt") as f:
            for title,s in SimpleFastaParser(f):
                tx,_,loc,*_ = title.split()
                if tx in want:
                    if loc!=want[tx] or tx in seq:
                        raise ValueError("cDNA mapping")
                    seq[tx] = s[:25]
    if seq.keys()!=want.keys():
        raise ValueError("Missing transcript")
    return seq


def bounds(left,right,strand):
    if strand=="1":
        return left-201,left+99
    if strand=="-1":
        return right-100,right+200
    raise ValueError("Unknown strand")


def extract(rows,root,out):
    from Bio import SeqIO
    out.mkdir(parents=True,exist_ok=False)
    data = []
    for sp,(name,digest) in GENOMES.items():
        path = root/(name+".2bit")
        with path.open("rb") as f:
            if hashlib.file_digest(f,"md5").hexdigest()!=digest:
                raise ValueError("Assembly checksum")
        with path.open("rb") as f:
            genome = SeqIO.parse(f,"twobit")
            for r in rows:
                if r["species"]!=sp:
                    continue
                (_,assembly,chrom),left,right = locus(r)
                strand = r["locus"].split(":")[-1]
                a,b = bounds(left,right,strand)
                region = genome["chr"+chrom].seq[a:b]
                if a<0 or len(region)!=300:
                    raise ValueError("Out of range")
                s = str(region if strand=="1" else region.reverse_complement()).upper()
                loc = f"chromosome:{assembly}:{chrom}:{a+1}:{b}:{strand}"
                data.append(dict(gene=r["gene"],promoter=s,promoter_locus=loc))
    save(out,data,genomes=GENOMES)


def screen(rows,source,inputs,out):
    from collections import Counter
    meta,seq = verified(inputs)
    by = {r["gene"]:r for r in seq}
    if set(by)!={r["gene"] for r in rows} or len(by)!=len(rows):
        raise ValueError("Inconsistent records")
    starts = anchors(rows,source)
    rejected = {}
    words,spans = set(),{}
    families = {}
    for r in rows:
        families.setdefault(r["family"],[]).append(r|by[r["gene"]])
    accepted = []
    for fam,rec in sorted(families.items(),key=lambda x:-int(x[1][0]["external"])):
        if len(rec)!=2 or len({r["external"] for r in rec})!=1:
            raise ValueError("Invalid pair")
        if any(set(r["promoter"])-set("ACGT") or len(r["promoter"])!=300 for r in rec):
            rejected[fam] = "ambiguous"
            continue
        if any(r["promoter"][200:225]!=starts[r["transcript"]] for r in rec):
            rejected[fam] = "anchor"
            continue
        w = set.union(*(keys(r["promoter"]) for r in rec))
        if w & words or not distinct_loci([dict(r,locus=r["promoter_locus"]) for r in rec],spans):
            rejected[fam] = "overlap"
            continue
        words.update(w)
        accepted.extend(rec)
    out.mkdir(parents=True,exist_ok=False)
    lost = Counter(rejected.values())
    external = sum(int(r["external"]) for r in accepted)
    print("pairs",len(accepted)//2,"lost",dict(lost),"external rows",external)
    with (out/"excluded.tsv").open("w") as f:
        csv.writer(f,delimiter="\t").writerows(sorted(rejected.items()))
    save(out,accepted,removed=dict(lost),external=external,cdna=CDNA,windows=meta["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--windows",type=Path)
    a=p.parse_args()
    _,rows=verified(a.source)
    if a.windows:
        screen(rows,a.root,a.windows,a.out)
    else:
        extract(rows,a.root,a.out)
