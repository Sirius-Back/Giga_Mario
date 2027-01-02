"""Verify reciprocal-development and new-target membership before reporting results."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from frozen_tissue import load,EXTERNAL,COHORT
from zsv import save


def screen(identity,span):
    return identity>=80 and span>=240 or identity>=90 and span>=150


def fasta(rows,tag):
    return "".join(f">{tag}{j}\n{r['dna']}\n" for j,r in enumerate(rows))


def run(root,out):
    rows,g=load(root)
    base,ext=rows[:8500],rows[8500:]
    for k in ("family","mgi","gene","block"):
        if {r[k] for r in base}&{r[k] for r in ext if r[k]}:
            raise ValueError(f"History overlap on {k}")
    if len(set((r["species"],r["block"]) for r in ext))!=len(ext):
        raise ValueError("Repeated component")
    out.mkdir()
    for name,r,tag in (("base",base,"s"),("new",ext,"e")):
        (out/(name+".fa")).write_text(fasta(r,tag),newline="\n")
    subprocess.run(["makeblastdb","-in","base.fa","-dbtype","nucl","-out","devdb"],cwd=out,check=True)
    subprocess.run(["blastn","-task","blastn","-word_size","11","-query","new.fa","-db","devdb",
                    "-strand","both","-dust","no","-num_threads","2","-max_target_seqs","8500",
                    "-evalue","1e-4","-outfmt","6 qseqid sseqid pident length qstart qend sstart send evalue bitscore",
                    "-out","hits.tsv"],cwd=out,check=True)
    stats=[]
    for sp in ("human","mouse"):
        touched=set()
        flagged=set()
        n=maxlen=0
        for line in (out/"hits.tsv").read_text().splitlines():
            q,s,p,_,l,r,*_=line.split()
            i,j=int(q[1:]),int(s[1:])
            if not (0<=i<len(ext) and 0<=j<len(base)):
                raise ValueError("Identifier mismatch")
            if ext[i]["species"]!=sp:
                continue
            n+=1
            span=abs(int(r)-int(l))+1
            maxlen=max(maxlen,span)
            touched.add(i)
            if screen(float(p),span):
                flagged.add(ext[i]["block"])
        stats.append(dict(species=sp,n=sum(r["species"]==sp for r in ext),hsps=n,
                          hit_queries=len(touched),longest=maxlen,flagged=len(flagged)))
    save(out,stats,cohort=COHORT,external=EXTERNAL,
         blast=subprocess.check_output(["blastn","-version"],text=True).splitlines()[0],
         hits_sha256=hashlib.sha256((out/"hits.tsv").read_bytes()).hexdigest())
    if any(v["flagged"] for v in stats):
        raise ValueError("Flagged components require review")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
