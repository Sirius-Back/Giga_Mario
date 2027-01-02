"""Curate independent human/mouse families from fixed Ensembl 113 downloads."""
import argparse
from bisect import bisect_left,insort
from collections import defaultdict, Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import subprocess

from windows import Components,RC
from zsv import save

BASE = "https://ftp.ensembl.org/pub/release-113/"
SOURCES = {"homo_sapiens":("Homo_sapiens.GRCh38",912,59544,57821),
           "mus_musculus":("Mus_musculus.GRCm39",38334,47322,8341)}
HOMOLOGY = "Compara.113.protein_default.homologies.tsv"


def fetch(root,download,sources=SOURCES):
    root.mkdir(exist_ok=True,parents=True)
    inputs,meta = {},{}
    for sp,(assembly,c,p,h) in sources.items():
        for kind,filename,check in [
            ("cds",f"fasta/{sp}/cds/{assembly}.cds.all.fa.gz",c),
            ("pep",f"fasta/{sp}/pep/{assembly}.pep.all.fa.gz",p),
            ("edges",f"tsv/ensembl-compara/homologies/{sp}/{HOMOLOGY}",h)]:
            path=root/(sp+"."+Path(filename).name)
            if download and not path.exists():
                subprocess.run(["curl","-fsSL","--retry","3","-o",str(path),BASE+filename],check=True)
            if int(subprocess.check_output(["sum","-r",str(path)]).split()[0])!=check:
                raise ValueError(f"Ensembl checksum failed: {path}")
            inputs[sp,kind] = path
            with path.open("rb") as f:
                meta[path.name] = dict(url=BASE+filename,sha256=hashlib.file_digest(f,"sha256").hexdigest())
    return inputs,meta


def relations(paths,sources=SOURCES):
    uf = Components([])
    edges = {}
    for sp in sources:
        with paths[sp,"edges"].open() as f:
            header=next(f).strip().split("\t")
            if header[4]!="homology_type" or header[13]!="is_high_confidence":
                raise ValueError(header)
            for line in f:
                row=line.rstrip().split("\t")
                if row[2]!=sp or row[7] not in sources:
                    continue
                a,b,typ = row[0],row[5],row[4]
                uf.parent.setdefault(a,a)
                uf.parent.setdefault(b,b)
                uf.link(a,b)
                if typ=="within_species_paralog" and sp==row[7]:
                    kind="paralog"
                elif typ=="ortholog_one2one" and sp!=row[7] and row[13]=="1":
                    kind="ortholog"
                else:
                    continue
                pair=tuple(sorted(((a,row[1]),(b,row[6]))))
                edges[pair]=(kind,row[14],min(float(row[3]),float(row[8])))
    return uf,edges


def proteins(paths,wanted,sources=SOURCES):
    from Bio.Seq import Seq
    from Bio.SeqIO.FastaIO import SimpleFastaParser
    result={}
    for sp in sources:
        by_transcript={}
        with gzip.open(paths[sp,"pep"],"rt") as f:
            for title,aa in SimpleFastaParser(f):
                fields=title.split()
                pid=fields[0].split(".")[0]
                if pid not in wanted or len(aa)<150 or set(aa)-set("ACDEFGHIKLMNPQRSTVWY"):
                    continue
                tags=dict(v.split(":",1) for v in fields[3:] if ":" in v)
                locus=fields[2].split(":")
                if locus[0]!="chromosome" or locus[2] not in [str(j) for j in range(1,26 if sp=='danio_rerio' else 23)]+["X","Y"]:
                    continue
                by_transcript[tags["transcript"]]=(tags["gene"],fields[0],aa)
        with gzip.open(paths[sp,"cds"],"rt") as f:
            for title,seq in SimpleFastaParser(f):
                fields=title.split()
                tx=fields[0]
                if tx not in by_transcript or set(seq)-set("ACGT") or len(seq)%3:
                    continue
                gene,pid,aa=by_transcript[tx]
                if "gene:"+gene not in fields or str(Seq(seq).translate()).removesuffix("*")!=aa:
                    continue
                key=(gene.split(".")[0],pid.split(".")[0])
                if key in result:
                    raise ValueError("Ambiguous translation")
                distal=seq[302:450:3]
                result[key]=dict(species=sp,gene=gene,protein=pid,transcript=tx,locus=fields[2],
                    dna=seq[:300],aa=aa[:100],length=len(aa),gc3=sum(b in "GC" for b in distal)/50)
    return result


def keys(s):
    rev=s.translate(RC)[::-1]
    return {min(s[j:j+41],rev[len(s)-41-j:len(s)-j]) for j in range(len(s)-40)}


def locus(record):
    typ,assembly,chrom,left,right,strand=record["locus"].split(":")
    if typ!="chromosome" or int(left)<1 or int(left)>int(right) or strand not in {"1","-1"}:
        raise ValueError("Invalid closed span")
    return (record["species"],assembly,chrom),int(left),int(right)


def distinct_loci(records,taken):
    additions=[]
    for record in records:
        key,left,right=locus(record)
        spans=taken.get(key,[])
        j=bisect_left(spans,(left,))
        if (j and spans[j-1][1]>=left) or (j<len(spans) and spans[j][0]<=right):
            return False
        if any(c==key and a<=right and b>=left for c,a,b in additions):
            return False
        additions.append((key,left,right))
    for key,left,right in additions:
        insort(taken.setdefault(key,[]),(left,right))
    return True


def select(uf,edges,records,cap,previous=()):
    # At most one pair per connected component across both tasks and all folds.
    chosen=defaultdict(list)
    used,seen,peptides=set(),set(),set()
    taken={}
    for r in previous:
        used.add(uf.find(r["gene"].split(".")[0]))
        seen.update(keys(r["dna"]))
        peptides.add(r["aa"])
        if not distinct_loci([r],taken):
            raise ValueError("Historical coordinate conflict")
    rng=random.Random(1437 if previous else 1427)
    candidates=sorted(edges)
    rng.shuffle(candidates)
    for kind in ("paralog","ortholog"):
        for pair in candidates:
            typ,hid,identity=edges[pair]
            group=uf.find(pair[0][0])
            if typ!=kind or group in used or any(k not in records for k in pair):
                continue
            a,b=(records[k] for k in pair)
            if a["dna"] in (b["dna"],b["dna"].translate(RC)[::-1]) or a["aa"]==b["aa"]:
                continue
            words=keys(a["dna"])|keys(b["dna"])
            if words&seen or {a["aa"],b["aa"]}&peptides:
                continue
            if not distinct_loci((a,b),taken):
                continue
            used.add(group)
            seen.update(words)
            peptides.update((a["aa"],b["aa"]))
            chosen[kind].append((group,hid,identity,a,b))
            if len(chosen[kind])==cap:
                break
    return chosen


def run(root,out,download,exclude=None):
    sources=dict(SOURCES)
    previous=[]
    if exclude:
        old=exclude/"scores.tsv"
        if hashlib.sha256(old.read_bytes()).hexdigest()!="aaabd58ac66302a75bec8e405ff7ab6b6cc698e99f6658c2482e4154f9ce95e6":
            raise ValueError("Unexpected original cohort")
        with old.open() as f:
            previous=list(csv.DictReader(f,delimiter="\t"))
        sources["danio_rerio"]=("Danio_rerio.GRCz11",41389,11525,2913)
    paths,meta=fetch(root,download,sources)
    out.mkdir(parents=True,exist_ok=False)
    uf,edges=relations(paths,sources)
    if previous:
        def eligible(pair,kind):
            fish=[g.startswith("ENSDARG") for g,p in pair]
            if kind=="paralog":
                return all(fish)
            return any(fish) and any(g.startswith("ENSG") for g,p in pair)
        edges={k:v for k,v in edges.items() if eligible(k,v[0])}
    records=proteins(paths,{pid for pair in edges for _,pid in pair},sources)
    chosen=select(uf,edges,records,2500,previous)
    n=min(len(chosen[t]) for t in ("ortholog","paralog"))//25*5
    if n<50:
        raise ValueError(f"Too few distinct families: {n}")
    rows=[]
    for kind in ("ortholog","paralog"):
        for j,(group,hid,identity,a,b) in enumerate(chosen[kind][:5*n]):
            for record in (a,b):
                rows.append(dict(kind=kind,panel=j//n,family=group,homology_id=hid,
                                 min_identity=identity,external=int(j%n<n//5),**record))
    print("Edges",Counter(x[0] for x in edges.values()),"verified",len(records),"families per panel",n)
    save(out,rows,sources=meta,verified=len(records),seed=1437 if previous else 1427,pairs_per_panel=n,
         previous_rows=len(previous),
         candidates=dict(Counter(x[0] for x in edges.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--exclude",type=Path)
    p.add_argument("--download",action="store_true")
    run(**vars(p.parse_args()))
