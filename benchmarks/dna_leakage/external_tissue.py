"""Create target-only candidates, followed by family, coordinate and sequence checks."""
import argparse
from bisect import bisect_left
from collections import Counter,defaultdict
import csv
import hashlib
from pathlib import Path
import random

from compara import keys,fetch,relations
from expanded import NEW
from intervention import verified
from nine_species import COHORT,PAST
from rna_panel import SOURCE
from tissue_data import GENOMES,ASSAYS,TISSUES,check,curated,read_tracks,overlap,RC,MGI
from tissue_panels import symbols
from tissue_pool import COHORT as POOLED
from windows import Components
from zsv import save

INVENTORY="fd2ecc848392eadffed921ea0c3bd7c74ba639bc1f50e033cd05fa81c2f8decd"


def inventory(base,out):
    old,mid,last,prior=[base/("20261228_v0"+str(i)) for i in (3,4,5,6)]
    a,_=fetch(old/"ensembl113",False,SOURCE)
    b,_=fetch(mid/"outgroups",False,NEW)
    c,_=fetch(last/"vertebrates",False,COHORT)
    graph,_=relations(a|b|c,SOURCE|NEW|COHORT)
    names=symbols(a)
    used=set()
    for name in (*PAST,"nine"):
        _,prev=verified((old if name in ("compara","fish") else last if name=="nine" else mid)/name)
        used.update(graph.find(r["gene"].split(".")[0]) for r in prev)
    meta,prev=verified(prior/"panels")
    if meta["scores_sha256"]!=POOLED:
        raise ValueError("Wrong pool")
    used.update(r["family"] for r in prev)
    with out.open("x",newline="\n") as f:
        for (sp,name),gene in names.items():
            if gene in graph.parent:
                fam=graph.find(gene)
                print(sp,name,gene,fam,int(fam in used),sep="\t",file=f)
    check(out,INVENTORY,"sha256")


def candidates(root,hg38,mgi,genes,out):
    from Bio import SeqIO
    check(genes,INVENTORY,"sha256")
    check(mgi,MGI,"sha256")
    classes=defaultdict(set)
    with mgi.open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            sp={"9606":"human","10090":"mouse"}.get(r["NCBI Taxon ID"])
            if sp:
                classes[sp,r["Symbol"]].add(r["DB Class Key"])
    tracks,_=read_tracks(root)
    rows=[]
    for sp,(code,_,ref,anno) in GENOMES.items():
        path=hg38 if sp=="human" else root/"mm10.2bit"
        db=root/(code+".refseq.gz")
        check(path,ref)
        check(db,anno)
        tx=curated(db,sp)
        genome=SeqIO.to_dict(SeqIO.parse(str(path),"twobit"))
        for species,name,gene,family,used in csv.reader(genes.open(encoding="utf-8"),delimiter="\t"):
            if sp!=species or used!="0" or name not in tx or len(classes[sp,name])>1:
                continue
            if len({(v[2],v[4]) for v in tx[name]})>1:
                continue
            _,transcript,c,t,s=min(tx[name])
            start=t-(150 if s=="+" else 149)
            dna=str(genome[c].seq[start:start+300]).upper()
            if len(dna)!=300 or set(dna)-set("ACGT"):
                continue
            if s=="-":
                dna=dna.translate(RC)[::-1]
            y={a+"_"+tissue:overlap(tracks[sp,a,tissue],c,start,start+300) for a in ASSAYS for tissue in TISSUES}
            rows.append(dict(species=sp,symbol=name,gene=gene,family=family,
                             mgi=next(iter(classes[sp,name]),""),transcript=transcript,
                             chrom=c,start=start,strand=s,dna=dna,**y))
    out.mkdir()
    save(out,rows,inventory=INVENTORY,counts=dict(Counter(r["species"] for r in rows)))


def nearby(a,x):
    i=bisect_left(a,x-1299)
    return i<len(a) and a[i]<x+1300


def partition(rows,old):
    uf=Components([r["family"] for r in rows])
    seen={}
    last={}
    for r in sorted(rows,key=lambda r:int(r["start"])):
        b=r["family"]
        c=(r["species"],r["chrom"])
        x=int(r["start"])
        if c in last and x-last[c][0]<1300:
            uf.link(last[c][1],b)
        last[c]=(x,b)
        for word in keys(r["dna"]):
            uf.link(b,seen.setdefault(word,b))
        if r["mgi"]:
            uf.link(b,seen.setdefault(("mgi",r["mgi"]),b))
    forbidden=set()
    loc=defaultdict(list)
    for sp,c,x,dna,fam,mgi in old:
        if fam in uf.parent:
            forbidden.add(uf.find(fam))
        if ("mgi",mgi) in seen:
            forbidden.add(uf.find(seen["mgi",mgi]))
        if c:
            loc[sp,c].append(x)
        for word in keys(dna):
            if word in seen:
                forbidden.add(uf.find(seen[word]))
    for a in loc.values():
        a.sort()
    for r in rows:
        if nearby(loc[r["species"],r["chrom"]],int(r["start"])):
            forbidden.add(uf.find(r["family"]))
    return uf,forbidden


def freeze(base,source,out):
    raw,rows=verified(source)
    if raw["inventory"]!=INVENTORY:
        raise ValueError("Inventory mismatch")
    old,mid,last,prior=[base/("20261228_v0"+str(i)) for i in (3,4,5,6)]
    inputs={}
    def past():
        for name,path in [("panels",prior),("assays",last),("windows",mid),
                          *((n,old if n in ("compara","fish") else last if n=="nine" else mid) for n in (*PAST,"nine"))]:
            meta,prev=verified(path/name)
            inputs[name]=meta["scores_sha256"]
            for r in prev:
                if name=="panels":
                    yield r["species"],r["chrom"],int(r["start"]),r["dna"],r["family"],r["mgi"]
                elif name=="assays":
                    yield "human",r["chrom"],int(r["start"]),r["dna"],None,None
                elif name=="windows":
                    _,build,c,x,*_=r["promoter_locus"].split(":")
                    yield ("human" if build=="GRCh38" else "other"),"chr"+c,int(x)-1,r["promoter"],None,None
                else:
                    yield "",None,None,r["dna"],None,None
    uf,bad=partition(rows,past())
    if inputs["panels"]!=POOLED:
        raise ValueError("Cohort mismatch")
    rng=random.Random(1556)
    rng.shuffle(rows)
    selected={}
    for r in rows:
        k=uf.find(r["family"])
        if k not in bad:
            selected.setdefault((k,r["species"]),dict(block=k,**r))
    counts=Counter(r["species"] for r in selected.values())
    if set(counts)!=set(GENOMES):
        raise ValueError("No external families")
    out.mkdir()
    save(out,list(selected.values()),input=raw["scores_sha256"],history=inputs,counts=dict(counts),
         components=len({k for k,s in selected}),excluded=len(bad),seed=1556)
    print(counts,len(bad),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    steps=p.add_subparsers(required=True)
    for func,names in ((inventory,"base out"),(candidates,"root hg38 mgi genes out"),(freeze,"base source out")):
        q=steps.add_parser(func.__name__)
        q.set_defaults(func=func)
        for name in names.split():
            q.add_argument("--"+name,type=Path,required=True)
    args=vars(p.parse_args())
    args.pop("func")(**args)
