"""Identify rat/rhesus intergenic candidates from reciprocal chain geometry, without tracks."""
import argparse
from collections import Counter
from pathlib import Path

from intergenic_bridges import best_small
from intergenic_repeats import write
from profile_panel import sha
from synteny_capacity import WIDTH, BUFFER, candidates, genes, index
from tissue_data import check
from windows import Components
from zsv import save

AUTOSOMES={f"chr{i}" for i in range(1,21)}
CHAINS={"rn6ToRheMac8.over.chain.gz":"2471d125d1241fb2a35a3911d75316f0",
        "rheMac8ToRn6.over.chain.gz":"a91f49e45f5a7a22a17a6a1b72af46b8"}
GENES={"rn6.refseq.gz":"df604a54344994fbef0abcd747dcfddf148bdfae8e2673bcac55b6144b410698",
       "rheMac8.refseq.gz":"922e5016c77c51d3350d1aebbbe2e81b1c7d58e8afdbe6f2d2e0c834e752f61d"}
FIELDS=("rat","start_rat","macaque","start_macaque","reverse","forward","back","flanks")


def connect(data,rule,sides=("rat","macaque")):
    """Use distinct ID namespaces for each chain direction and chromosome set."""
    if rule not in ("interval","parent","joint"):
        raise ValueError("Unknown isolation rule")
    graph=Components(range(len(data)))
    if len(sides)!=2 or len(set(sides))!=2:
        raise ValueError("Expected distinct coordinate systems")
    for chrom,key in zip(sides,("forward","back")):
        start="start_"+chrom
        parent={}
        last={}
        for i in sorted(range(len(data)),key=lambda i:(data[i][chrom],data[i][start],i)):
            row=data[i]
            if rule!="interval":
                graph.link(i,parent.setdefault(row[key],i))
            c,x=row[chrom],row[start]
            if rule!="parent" and c in last and x<last[c][0]+WIDTH:
                graph.link(i,last[c][1])
            last[c]=(x,i)
    return [graph.find(i) for i in range(len(data))]


def summary(data,sides=("rat","macaque")):
    result=[]
    if not data:
        raise ValueError("No compatible intervals")
    for rule in ("interval","parent","joint"):
        labels=connect(data,rule,sides)
        sizes=Counter(labels)
        result.append(dict(rule=rule,pairs=len(data),reverse=sum(x["reverse"] for x in data),
                           groups=len(sizes),largest=max(sizes.values()),singletons=sum(n==1 for n in sizes.values()),
                           smaller=best_small(sizes.values())))
        for row,g in zip(data,labels):
            row[rule]=g
    return result


def run(sources,out):
    measure(sources,out,CHAINS,GENES,(AUTOSOMES,AUTOSOMES),("rat","macaque"))


def measure(sources,out,chains,annotations,chromosomes,sides):
    """The two directional inputs follow the order of the species, including their chromosome sets."""
    if not all(len(k)==2 for k in (chains,annotations,chromosomes,sides)):
        raise ValueError("Incomplete panel specification")
    fields=(sides[0],"start_"+sides[0],sides[1],"start_"+sides[1],*FIELDS[4:])
    if out.exists():
        raise FileExistsError(out)
    for name,digest in chains.items():
        check(sources/name,digest)
    for name,digest in annotations.items():
        check(sources/name,digest,"sha256")
    sizes=({}, {})
    src,dst=[index(sources/path,sizes[i],sizes[1-i],chromosomes[i]) for i,path in enumerate(chains)]
    spans=[genes(sources/path,chromosomes[i]) for i,path in enumerate(annotations)]
    counts=Counter()
    data=[dict(pair=i,**dict(zip(fields,r))) for i,r in enumerate(candidates(src,dst,sizes,spans,counts))]
    scores=summary(data,sides)
    out.mkdir()
    receipt=write(out/"candidates.tsv",data)
    save(out,scores,counts=counts,width=WIDTH,buffer=BUFFER,candidates=receipt,
         inputs={name:sha(sources/name) for name in (*chains,*annotations)},
         note="Coordinate upper bounds only. No identities, history screen, assay calls or model evaluation.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("sources","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
