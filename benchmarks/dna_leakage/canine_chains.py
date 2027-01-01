"""Trace dog-cat MAF records to Compara chain groups before inspecting any assays."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import re

from canine_map import AUTOSOMES, WIDTHS, parse, stream
from canine_reverse import digest
from canine_windows import ARCHIVE, AXES, BANDS, interval, windows
from intergenic_repeats import write
from intervention import verified
from refit_ledger import require
from zsv import save

MLSS="1985"
BLOCKS=2231328
HEAD=re.compile(rb"^a# id: ([0-9]+)\s*$",re.M)
KEYS=("dog","dog_start","cat","cat_start","reverse","matches","width","band")


def check_inputs(source):
    checks={}
    for line in (source/"checks.sha256").read_text().splitlines():
        value,name=line.split()
        require(name not in checks,"Duplicate receipt")
        checks[name]=value
    require(set(checks)=={"method_link_species_set.txt.gz","ensembl_compara_113.sql.gz",
                          "genomic_align_block.txt.gz","blocks.tsv"},"Wrong input list")
    for name,value in checks.items():
        require(digest(source/name)==value,"Changed database input")
    with gzip.open(source/"method_link_species_set.txt.gz","rt") as f:
        pair,=(line.split("\t") for line in f if line.startswith(MLSS+"\t"))
    require(pair[1]=="16" and pair[3]=="Clfa-Fcat LastZ (on Clfa)","Wrong comparison")
    with gzip.open(source/"ensembl_compara_113.sql.gz","rt") as f:
        ddl=f.read().split("CREATE TABLE `genomic_align_block` (")[1].split("PRIMARY KEY")[0]
    require(re.findall(r"^\s*`(\w+)`",ddl,re.M)==[
        "genomic_align_block_id","method_link_species_set_id","score","perc_id",
        "length","group_id","level_id","direction"],"Wrong column order")
    return checks


def inventory(lines):
    lookup={}
    for line in lines:
        k,mlss,_,_,n,g,_,_=line.rstrip("\n").split("\t")
        require(mlss==MLSS and k.isdigit() and int(k)>0 and int(k) not in lookup,
                "Invalid or duplicate block ID")
        require(n.isdigit() and int(n)>0 and g.isdigit() and int(g)>0,"Missing length or group")
        lookup[int(k)]=(int(n),int(g))
    return lookup


def trace(chunks,lookup,sizes,tracks):
    for i,data in enumerate(chunks,1):
        ids=(int(m[1]) for m in HEAD.finditer(data))
        for key,pair in zip(ids,parse(data,sizes,coordinates=True),strict=True):
            require(key in lookup,"Repeated MAF ID or missing SQL block")
            width,parent=lookup.pop(key)
            dog,cat=pair
            require(width==len(dog[1])==len(cat[1]),"Alignment length mismatch")
            x=interval(dog,0,dog[3])
            y=interval(cat,0,cat[3])
            reverse=dog[4]!=cat[4]
            if reverse:y=cat[5]-y-cat[3]
            tracks[parent].append((dog[0],cat[0],reverse,x,x+dog[3],y,y+cat[3]))
            if dog[0] in AUTOSOMES[0] and cat[0] in AUTOSOMES[1]:
                for r in windows(pair):
                    yield key,parent,r
        if i%1000==0:print("files",i,"unmatched",len(lookup),flush=True)
    require(not lookup,"SQL blocks missing in MAF")


def coherent(records):
    """Require one pair of axes and orientation, with no reordered or overlapping blocks."""
    last_x=last_y=0
    for dog,cat,rev,x,xstop,y,ystop in sorted(records):
        if (dog,cat,rev)!=records[0][:3] or x<last_x or y<last_y:
            return False
        last_x,last_y=xstop,ystop
    return True


def join(source,positions):
    joined=[]
    for i,((key,parent,r),p) in enumerate(zip(source,positions,strict=True)):
        require(all(str(r[k])==p[k] for k in KEYS),"Window mismatch")
        joined.append(dict(row=i,block=key,parent=parent,width=r["width"],band=r["band"],
                           intergenic=int(p["intergenic"]),unique_maf=int(p["unique_maf"])))
    return joined


def summarize(rows,stages):
    results=[]
    for w in WIDTHS:
        for band in (*BANDS,"all"):
            selected=[r for r in rows if r["width"]==w and (band=="all" or r["band"]==band)]
            for stage in stages:
                sample=[r for r in selected if stage=="spans" or r[stage]]
                counts=Counter(r["parent"] for r in sample if r["coherent"])
                results.append(dict(width=w,band=band,stage=stage,windows=len(sample),
                    blocks=len({r["block"] for r in sample}),unresolved=len(sample)-sum(counts.values()),
                    chains=len(counts),largest=max(counts.values(),default=0)))
    return results


def run(archive,source,axes,forward,out,paired=None):
    info,table=verified(axes)
    m,totals=verified(forward)
    require(not out.exists() and digest(archive)==m["archive"]==ARCHIVE
            and info["scores_sha256"]==m["axes"]==AXES
            and digest(forward/"positions.tsv")==m["positions"],"Mismatched forward inputs")
    checks=check_inputs(source)
    sizes={(r["species"],r["chrom"]):int(r["bases"]) for r in table}
    with (source/"blocks.tsv").open() as f:lookup=inventory(f)
    require(len(lookup)==BLOCKS,"Unexpected SQL inventory")
    tracks=defaultdict(list)
    with (forward/"positions.tsv").open() as f:
        rows=join(trace(stream(archive),lookup,sizes,tracks),csv.DictReader(f,delimiter="\t"))
    require(len(sizes)==len(table) and sum(map(len,tracks.values()))==BLOCKS,"Incomplete axis check")
    invalid={k for k,v in tracks.items() if not coherent(v)}
    for r in rows:r["coherent"]=int(r["parent"] not in invalid)
    stages=["spans","intergenic","unique_maf"]
    back=None
    if paired is not None:
        p,totals=verified(paired)
        require(p["forward"]==m["scores_sha256"] and digest(paired/"positions.tsv")==p["positions"],
                "Mismatched reciprocal inputs")
        back=p["scores_sha256"]
        with (forward/"positions.tsv").open() as a,(paired/"positions.tsv").open() as b:
            for r,u,v in zip(rows,csv.DictReader(a,delimiter="\t"),csv.DictReader(b,delimiter="\t"),strict=True):
                require(u.items()<=v.items(),"Different forward ledger")
                r["reciprocal"]=int(v["reciprocal"])
        stages.append("reciprocal")
    result=summarize(rows,stages)
    expected={(int(t["width"]),t["band"],s):int(t[s]) for t in totals for s in stages}
    actual={(r["width"],r["band"],r["stage"]):r["windows"] for r in result if r["band"]!="all"}
    require(actual==expected,"Different selection counts")
    out.mkdir()
    save(out,result,ledger=write(out/"parents.tsv",rows),checks=checks,archive=ARCHIVE,axes=AXES,
         forward=m["scores_sha256"],paired=back,blocks=BLOCKS,parents=len(tracks),invalid=len(invalid),
         note="Group IDs from Compara 113, MLSS 1985. No claim of independent families.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","source","axes","forward","out","--paired"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
