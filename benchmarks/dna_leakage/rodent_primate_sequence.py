"""Audit oriented 300-base identities and historical sequence contacts before any liver assay."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from pathlib import Path

from intergenic_bridges import read
from intergenic_history import ARCHIVE, RC, records, words
from intergenic_repeats import write
from intervention import verified
from rodent_primate_intervals import WIDTH, connect
from tissue_data import check
from windows import Components
from zsv import save

GENOMES={"rn6.2bit":"2e3c4ecce2b8065de59c7be255e6eb60",
         "rheMac8.2bit":"6c0f80cfe3dc1be5727ddda0a7badd5c"}
BANDS=("lt70","70to80","ge80","invalid")
COLUMNS=("pair","start_rat","start_macaque","reverse","forward","back","interval","parent","joint","flanks")


def oriented(a,b,reverse):
    if len(a)!=WIDTH or len(b)!=WIDTH or reverse not in (0,1):
        raise ValueError("Incomplete window or invalid orientation")
    a,b=a.upper(),b.upper()
    if (set(a)|set(b))-set(b"ACGT"):
        return -1,"invalid"
    if reverse:
        b=b.translate(RC)[::-1]
    matches=sum(x==y for x,y in zip(a,b))
    return matches,"lt70" if matches<210 else "70to80" if matches<240 else "ge80"


def sequences(sources,data):
    from Bio import SeqIO
    genomes=[]
    for name,digest in GENOMES.items():
        path=sources/name
        check(path,digest)
        genomes.append(SeqIO.to_dict(SeqIO.parse(str(path),"twobit")))
    for r in data:
        pair=[]
        for genome,sp in zip(genomes,("rat","macaque")):
            seq=genome[r[sp]].seq
            x=r["start_"+sp]
            if not 0<=x<=len(seq)-WIDTH:
                raise ValueError("Outside assembly")
            pair.append(str(seq[x:x+WIDTH]).encode("ascii"))
        yield pair


def audit(data,pairs,prior):
    if not data or [r["pair"] for r in data]!=list(range(len(data))):
        raise ValueError("Expected complete ordered pairs")
    graph=Components(range(len(data)))
    owner={}
    detail=[]
    for r,pair in zip(data,pairs,strict=True):
        i=r["pair"]
        graph.link(i,r["joint"])
        matches,band=oriented(*pair,r["reverse"])
        for seq in pair:
            for w in words(seq):
                graph.link(i,owner.setdefault(w,i))
        detail.append(dict(pair=i,joint=r["joint"],matches=matches,band=band,reverse=r["reverse"],
                           masked_bases=sum(sum(97<=x<=122 for x in s) for s in pair)))
    # Map a shared word to its final component. Flag every contact, even if a different
    # pair in that component supplied the first occurrence of this word.
    contact=defaultdict(set)
    inventory=Counter()
    for name,seq in prior:
        inventory[name]+=1
        for w in words(seq):
            i=owner.get(w)
            if i is not None:
                contact[graph.find(i)].add(name)
    if not inventory:
        raise ValueError("Empty historical inventory")
    bad={graph.find(r["pair"]) for r in detail if r["band"]=="invalid"}
    for r in detail:
        g=graph.find(r["pair"])
        r.update(group=g,ambiguous_group=int(g in bad),historical_group=int(g in contact),
                 historical_sources=",".join(sorted(contact.get(g,()))),
                 retained=int(g not in bad and g not in contact))
    return detail,inventory


def summarize(detail):
    for stage in ("initial","valid_groups","sequence_screen"):
        chosen=[r for r in detail if stage=="initial" or
                (stage=="valid_groups" and not r["ambiguous_group"]) or
                (stage=="sequence_screen" and r["retained"])]
        bands=defaultdict(set)
        for r in chosen:
            bands[r["group"]].add(r["band"])
        for band in ("all",*BANDS):
            part=[r for r in chosen if band=="all" or r["band"]==band]
            sizes=Counter(r["group"] for r in part)
            yield dict(stage=stage,band=band,pairs=len(part),groups=len(sizes),
                       mixed=sum(len(bands[g])>1 for g in sizes),largest=max(sizes.values(),default=0),
                       reverse=sum(r["reverse"] for r in part),
                       historical=sum(r["historical_group"] for r in part),
                       ambiguous=sum(r["ambiguous_group"] for r in part))


def run(sources,intervals,archive,out):
    if out.exists():
        raise FileExistsError(out)
    info,summary=verified(intervals)
    if info["width"]!=300 or info["buffer"]!=5000 or len(summary)!=3:
        raise ValueError("Unexpected coordinate screen")
    data=read(intervals/"candidates.tsv",info["candidates"])
    for r in data:
        for k in COLUMNS:
            r[k]=int(r[k])
    if (connect(data,"joint")!=[r["joint"] for r in data] or
            len(data)!=info["counts"]["intergenic"]):
        raise ValueError("Changed component IDs or count")
    with gzip.open(archive,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE:
            raise ValueError("Changed history")
    prior=((name,seq) for name,_,_,_,_,_,seq in records(archive))
    detail,inventory=audit(data,sequences(sources,data),prior)
    if inventory["pair"]!=13888:
        raise ValueError("Incomplete prior intergenic panel")
    out.mkdir()
    save(out,list(summarize(detail)),coordinates=info["candidates"],history=ARCHIVE,
         inventory=dict(inventory),references=GENOMES,details=write(out/"pairs.tsv",detail),
         note="Whole-group sequence screen only. Projection to older assemblies remains to be verified.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sources","intervals","archive","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
