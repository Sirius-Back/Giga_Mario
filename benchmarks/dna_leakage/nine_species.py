"""Quarantine historical families on a nine-species graph before new pair sampling."""
import argparse
from collections import Counter, defaultdict
import gzip
from pathlib import Path
import random

from compara import distinct_loci,fetch,keys,relations
from expanded import NEW,crossings
from intervention import verified
from rna_panel import SOURCE,HISTORY
from zsv import save

COHORT={
    "oryzias_latipes":("Oryzias_latipes.ASM223467v1",43219,14510,63535),
    "gasterosteus_aculeatus":("Gasterosteus_aculeatus.GAculeatus_UGA_version5",50604,6695,26048),
    "gallus_gallus":("Gallus_gallus.bGalGal1.mat.broiler.GRCg7b",14466,48020,59263),
    "meleagris_gallopavo":("Meleagris_gallopavo.Turkey_5.1",57796,15220,17722),
}
PREFIXES=("ENSORLG","ENSGACG","ENSGALG","ENSMGAG")
PAST=HISTORY|{
    "rna":"e326ba1e4eca00746321b8f934673924fb9bf21a80ca44ab058d1518c8667146",
    "expanded_fixed":"d9de2314acc8008e4182c6f2ebb6da60bd9bc81c141df939e2630903dbbbc494",
}


def primary(sp,loc):
    fields=loc.split(":")
    if len(fields)!=6:
        return False
    label,assembly,chrom,a,b,strand=fields
    valid=(chrom in {"Z","W"} or (chrom.isdigit() and 1<=int(chrom)<=40))
    if sp=="gasterosteus_aculeatus":
        valid=chrom in "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI Y".split()
    return (label in {"primary_assembly","chromosome"} and
            assembly==COHORT[sp][0].split(".",1)[1] and
            valid and
            1<=int(a)<=int(b) and strand in {"1","-1"})


def proteins(paths,wanted):
    from Bio.Seq import Seq
    from Bio.SeqIO.FastaIO import SimpleFastaParser
    result={}
    for sp in COHORT:
        tx={}
        with gzip.open(paths[sp,"pep"],"rt") as f:
            for title,aa in SimpleFastaParser(f):
                pid,_,loc,*tags=title.split()
                if pid.split(".")[0] not in wanted or not primary(sp,loc):
                    continue
                if len(aa)<150 or set(aa)-set("ACDEFGHIKLMNPQRSTVWY"):
                    continue
                tags=dict(t.split(":",1) for t in tags if ":" in t)
                t=tags["transcript"]
                if t in tx:
                    raise ValueError("Transcript collision")
                tx[t]=pid,tags["gene"],loc,aa
        with gzip.open(paths[sp,"cds"],"rt") as f:
            for title,dna in SimpleFastaParser(f):
                t,_,loc,*tags=title.split()
                if t not in tx or len(dna)%3 or set(dna)-set("ACGT"):
                    continue
                pid,gene,place,aa=tx[t]
                if place!=loc or "gene:"+gene not in tags or str(Seq(dna).translate()).removesuffix("*")!=aa:
                    continue
                k=(gene.split(".")[0],pid.split(".")[0])
                if k in result:
                    raise ValueError("Translation collision")
                result[k]=dict(species=sp,gene=gene,protein=pid,transcript=t,source_locus=loc,
                               locus="chromosome:"+loc.split(":",1)[1],dna=dna[:300],
                               aa=aa[:100],length=len(aa),gc3=sum(b in "GC" for b in dna[302:450:3])/50)
    return result


def quota(n):
    return min(n//25*5,250) if n>=125 else 0


def run(history,inputs,root,out):
    from Bio.Seq import Seq
    first,a=fetch(history/"ensembl113",False,SOURCE)
    second,b=fetch(inputs/"outgroups",False,NEW)
    third,c=fetch(root/"vertebrates",False,COHORT)
    uf,edges=relations(first|second|third,SOURCE|NEW|COHORT)
    used,seen,peptides=set(),set(),set()
    audit={}
    for name,digest in PAST.items():
        meta,rows=verified((history if name in HISTORY else inputs)/name)
        if meta["scores_sha256"]!=digest:
            raise ValueError("Unexpected history")
        audit[name]=dict(crossings(rows,uf))
        for r in rows:
            used.add(uf.find(r["gene"].split(".")[0]))
            for dna in {r["dna"],r.get("offset",r["dna"])}:
                seen.update(keys(dna))
                peptides.add(str(Seq(dna).translate()))
    base,assays=verified(root/"assays")
    for r in assays:
        seen.update(keys(r["dna"]))
    candidates=sorted(pair for pair in edges if all(g.startswith(PREFIXES) for g,p in pair)
                      and uf.find(pair[0][0]) not in used)
    records=proteins(third,{p for pair in candidates for g,p in pair})
    random.Random(1491).shuffle(candidates)
    chosen=defaultdict(list)
    spans={}
    # Reserve orthology first in this extension. No relation can reuse a component.
    for kind in ("ortholog","paralog"):
        for pair in candidates:
            t,hid,identity=edges[pair]
            group=uf.find(pair[0][0])
            if t!=kind or group in used or any(k not in records for k in pair):
                continue
            rec=[records[k] for k in pair]
            words=set.union(*(keys(r["dna"]) for r in rec))
            aa={r["aa"] for r in rec}
            if len(aa)!=2 or aa&peptides or seen&words or not distinct_loci(rec,spans):
                continue
            chosen[t].append((group,hid,identity,rec))
            seen.update(words)
            peptides.update(aa)
            used.add(group)
    result=[]
    capacity={}
    for kind in ("ortholog","paralog"):
        count=len(chosen[kind])
        n=quota(count)
        capacity[kind]=dict(eligible=count,per_panel=n)
        for i,(group,hid,identity,rec) in enumerate(chosen[kind][:5*n]):
            for r in rec:
                result.append(dict(kind=kind,panel=i//n,family=group,homology_id=hid,
                                   min_identity=identity,external=int(i%n<n//5),**r))
    print(capacity,audit,Counter(r["species"] for r in result),flush=True)
    if not result:
        raise ValueError("Insufficient independent families")
    out.mkdir()
    save(out,result,species_rows=dict(Counter(r["species"] for r in result)),sources=a|b|c,
         prior=PAST,k562=base["scores_sha256"],capacity=capacity,prior_crossings=audit,
         candidates=dict(Counter(edges[p][0] for p in candidates)),verified=len(records),seed=1491)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("history","inputs","root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
