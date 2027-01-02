"""Assay-blind transfer eligibility for intergenic regions in the earlier adult liver cohorts."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from Bio import SeqIO
from intergenic_history import ARCHIVE, records
from liver_lift import BUILDS, CHAINS, orient, reciprocal
from liver_panel import META
from tissue_data import check
from windows import Components
from zsv import save

GENOMES={"hg19":"797bdb4391cbe23bd30268d41d0d86676fd7b36b7f8e76797b1882d585766fa3",
         "mm9":"27c4d3d0f35b8c04ddf9a6e9c658dc4b0c5f2a9ac91188105f4aae5dbae34439"}
QUARANTINE="7ef5dd6690083834876da43bbad7f396c416ce8c94c9f8d1660b0668dcfa0ef1"


def chromosomes(meta,files):
    check(meta/"liver.tsv",META,"sha256")
    with (meta/"liver.tsv").open() as f:
        info=[r for r in csv.DictReader(f,delimiter="\t") if r["candidate"]=="1"]
    pins=json.loads(Path(__file__).with_name("liver_peaks.json").read_text())
    if len(info)!=17 or len(pins)!=17 or set(pins)!={r["gsm"] for r in info}:
        raise ValueError("Unexpected liver inventories")
    sets=defaultdict(list)
    for r in info:
        k=r["gsm"]
        sp={"GSE164870":"human","GSE243630":"mouse"}[r["series"]]
        file=files/(k+".bed.gz")
        check(file,pins[k],"sha256")
        with gzip.open(file,"rb") as f:
            sets[sp].append({line.split(b"\t",1)[0].decode("ascii") for line in f})
    if (len(sets["human"]),len(sets["mouse"]))!=(13,4):
        raise ValueError("Library count")
    return {sp:set.intersection(*v) for sp,v in sets.items()}


def projected(sp,queries,builds,covered):
    src,dst=BUILDS[sp]
    def chain(x,y):
        name=x+"To"+y.capitalize()+".over.chain.gz"
        check(builds/name,CHAINS[name],"sha256")
        return gzip.open(builds/name,"rt")
    with chain(src,dst) as forward,chain(dst,src) as inverse:
        hits=reciprocal([q[:3] for q in queries],forward,inverse)
    ref=builds/(dst+".2bit")
    check(ref,GENOMES[dst],"sha256")
    genome=SeqIO.to_dict(SeqIO.parse(str(ref),"twobit"))
    for (_,_,_,seq),h in zip(queries,hits,strict=True):
        if isinstance(h,str):
            yield h,"",""
            continue
        c,a,b,rev=h
        dna=str(genome[c].seq[a:b]).upper()
        if len(dna)!=len(seq):
            raise ValueError("Reference boundary")
        status="missing_chromosome" if c not in covered else (
            "identical" if orient(dna,"+",rev)==seq else "changed")
        yield status,a,int(rev)


def regroup(data,width,coarse):
    field="coarse" if coarse else "local"
    use="keep_coarse" if coarse else "keep"
    selected=[r for r in data if r[use]]
    links=Components(r["pair"] for r in selected)
    first={}
    for r in selected:
        links.link(r["pair"],first.setdefault(r[field],r["pair"]))
    for sp in BUILDS:
        intervals=sorted((r[sp+"_chrom"],r[sp+"_pos"],r["pair"]) for r in selected if r[sp+"_pos"]!="")
        prev=None
        for c,x,i in intervals:
            if prev and c==prev[0] and x<prev[1]+width:
                links.link(i,prev[2])
            prev=c,x,i
    def ok(r,sp):
        return r[sp+"_status"]=="identical"
    rejected={links.find(r["pair"]) for r in selected if not all(ok(r,sp) for sp in BUILDS)}
    counts=Counter()
    for r in data:
        group=links.find(r["pair"]) if r[use] else ""
        r[field+"_joint"]=group
        r[field+"_pass"]=int(group!="" and group not in rejected)
        if r[field+"_pass"]:
            counts[group]+=1
    return dict(width=width,rule=field,pairs=len(selected),
                human=sum(ok(r,"human") for r in selected),mouse=sum(ok(r,"mouse") for r in selected),
                both=sum(all(ok(r,s) for s in BUILDS) for r in selected),
                retained=sum(counts.values()),groups=len(counts),largest=max(counts.values(),default=0))


def run(archive,history,meta,files,out):
    if out.exists():
        raise FileExistsError(out)
    with gzip.open(archive,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE:
            raise ValueError("Mismatched reference archive")
    check(history/"quarantine.tsv",QUARANTINE,"sha256")
    with (history/"quarantine.tsv").open() as f:
        rows=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(f,delimiter="\t") if r["keep"]=="1"]
    covered=chromosomes(meta,files)
    inputs={(i,sp):(c.decode("ascii"),x,s.upper().decode("ascii"))
            for k,i,sp,c,x,_,s in records(archive) if k=="pair"}
    for sp in BUILDS:
        queries=[]
        for r in rows:
            c,x,seq=inputs[r["pair"],sp.encode()]
            w=r["width"]
            shift=(len(seq)-w)//2
            if shift<0:
                raise ValueError("Window width")
            r[sp+"_chrom"]=c
            queries.append((c,x+shift,x+shift+w,seq[shift:shift+w]))
        for r,hit in zip(rows,projected(sp,queries,meta/"lifts",covered[sp]),strict=True):
            r[sp+"_status"],r[sp+"_pos"],r[sp+"_rev"]=hit
    report=[]
    for w in (300,2114):
        subset=[r for r in rows if r["width"]==w]
        for coarse in (False,True):
            report.append(regroup(subset,w,coarse))
    out.mkdir()
    with (out/"mapped.tsv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save(out,report,archive=ARCHIVE,quarantine=QUARANTINE,chains=CHAINS,references=GENOMES,
         chromosomes={sp:sorted(v) for sp,v in covered.items()},metadata=META,
         mapped=hashlib.sha256((out/"mapped.tsv").read_bytes()).hexdigest(),
         note="Reused liver series. Chromosome presence only. No target calls, shifts or efficacy tests.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","history","meta","files","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
