"""Audit new clade capacity and earlier family boundaries under a larger graph."""
import argparse
from collections import Counter,defaultdict
import gzip
from pathlib import Path
import random

from compara import distinct_loci,fetch,keys,relations
from intervention import verified
from rna_panel import SOURCE,HISTORY
from zsv import save

NEW = {"caenorhabditis_elegans":("Caenorhabditis_elegans.WBcel235",40278,43115,64638),
       "drosophila_melanogaster":("Drosophila_melanogaster.BDGP6.46",54764,55755,20243)}
CHROM = {"caenorhabditis_elegans":set("I II III IV V X".split()),
         "drosophila_melanogaster":set("2L 2R 3L 3R 4 X Y".split())}


def primary(sp,loc):
    fields=loc.split(":")
    if len(fields)!=6:
        return False
    label="primary_assembly" if sp=="drosophila_melanogaster" else "chromosome"
    return (fields[0]==label and fields[1]==NEW[sp][0].split(".",1)[1] and fields[2] in CHROM[sp]
            and 1<=int(fields[3])<=int(fields[4]) and fields[5] in ("1","-1"))


def raw_proteins(paths,ids):
    from Bio.Seq import Seq
    from Bio.SeqIO.FastaIO import SimpleFastaParser
    for sp in NEW:
        trans = {}
        with gzip.open(paths[sp,"pep"],"rt") as f:
            for title,aa in SimpleFastaParser(f):
                pid,_,loc,*fields = title.split()
                if pid not in ids or len(aa)<150 or set(aa)-set("ACDEFGHIKLMNPQRSTVWY"):
                    continue
                if not primary(sp,loc):
                    continue
                tags = dict(v.split(":",1) for v in fields if ":" in v)
                tx = tags["transcript"]
                if tx in trans:
                    raise ValueError("Transcript collision")
                trans[tx] = tags["gene"],pid,aa,loc
        with gzip.open(paths[sp,"cds"],"rt") as f:
            for title,seq in SimpleFastaParser(f):
                tx,_,loc,*fields = title.split()
                if tx not in trans or len(seq)%3 or set(seq)-set("ACGT"):
                    continue
                gene,pid,aa,protein_loc = trans[tx]
                if protein_loc!=loc:
                    continue
                if "gene:"+gene not in fields or str(Seq(seq).translate()).removesuffix("*")!=aa:
                    continue
                if not primary(sp,loc):
                    continue
                yield (gene,pid),dict(species=sp,gene=gene,protein=pid,transcript=tx,
                                      source_locus=loc,locus="chromosome:"+loc.split(":",1)[1],dna=seq[:300],
                                      aa=aa[:100],length=len(aa),gc3=sum(b in "GC" for b in seq[302:450:3])/50)


def crossings(rows,uf):
    groups = defaultdict(set)
    for r in rows:
        k = r.get("kind","assay"),int(r["panel"]),uf.find(r["gene"].split(".")[0])
        groups[k].add(int(r["external"]))
    return Counter(f"{t}_{j}" for (t,j,_),v in groups.items() if len(v)>1)


def run(history,inputs,out):
    old,a=fetch(history/"ensembl113",False,SOURCE)
    new,b=fetch(inputs/"outgroups",False,NEW)
    uf,edges=relations(old|new,SOURCE|NEW)
    history_hashes = HISTORY|{"rna":"e326ba1e4eca00746321b8f934673924fb9bf21a80ca44ab058d1518c8667146"}
    audit={}
    seen=set()
    peptides=set()
    used=set()
    for name,digest in history_hashes.items():
        meta,rows=verified((inputs if name=="rna" else history)/name)
        if meta["scores_sha256"]!=digest:
            raise ValueError("Unexpected history")
        audit[name]=dict(crossings(rows,uf))
        for r in rows:
            used.add(uf.find(r["gene"].split(".")[0]))
            for dna in {r["dna"],r.get("offset",r["dna"])}:
                from Bio.Seq import Seq
                peptides.add(str(Seq(dna).translate()))
                seen.update(keys(dna))
    def fresh(g):
        return g.startswith(("WBGene","FBgn"))
    candidates=sorted(pair for pair in edges if all(fresh(g) for g,p in pair) and uf.find(pair[0][0]) not in used)
    records=dict(raw_proteins(new,{p for pair in candidates for g,p in pair}))
    random.Random(1463).shuffle(candidates)
    chosen=defaultdict(list)
    spans={}
    for kind in ("paralog","ortholog"):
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
    for kind in ("paralog","ortholog"):
        count=len(chosen[kind])
        n=min(250,count//25*5)
        capacity[kind]=dict(eligible=count,per_panel=n if n>=25 else 0)
        if n<25:
            continue
        for i,(group,hid,identity,rec) in enumerate(chosen[kind][:5*n]):
            for r in rec:
                result.append(dict(kind=kind,panel=i//n,family=group,homology_id=hid,
                                   min_identity=identity,external=int(i%n<n//5),**r))
    stats=dict(species_rows=dict(Counter(r["species"] for r in result)),sources=a|b,previous=history_hashes,capacity=capacity,prior_crossings=audit,
               candidates=dict(Counter(edges[p][0] for p in candidates)),verified=len(records),seed=1463)
    print({k:v for k,v in stats.items() if k not in ("sources","previous")},flush=True)
    out.mkdir(parents=True,exist_ok=False)
    if not result:
        import json
        (out/"capacity.json").write_text(json.dumps(stats,indent=2))
        return
    save(out,result,**stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("history","inputs","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
