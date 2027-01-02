"""Check the dog/cat reference inventory against the Compara MAF before mapping."""
import argparse
from collections import Counter
import gzip
import hashlib
from pathlib import Path

from canine_map import AUTOSOMES, SPECIES
from intervention import verified
from refit_ledger import require
from zsv import save

BUILDS = (("ROS_Cfam_1.0", "GCA_014441545.1"), ("Felis_catus_9.0", "GCA_000181335.4"))
SUMS = (("14738 709328","38071 16411"), ("08261 735452","43958 16177"))


def check(path, published):
    require(path.with_name(path.name+".check").read_text().strip()==published,"Unexpected published sum")
    digest,name=path.with_name(path.name+".sha256").read_text().split()
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    require(name==path.name and h.hexdigest()==digest,"Changed reference")
    return digest


def sizes(lines,build):
    lengths={}
    expected=observed=0
    for line in lines:
        if line.startswith(b">"):
            require(observed==expected,"Truncated sequence")
            name,_,region,*_=line[1:].decode().split()
            kind,assembly,chrom,first,last,strand=region.split(":")
            require(name==chrom and name not in lengths and assembly==build and first=="1"
                    and strand=="1" and int(last)>0,"Invalid reference record")
            expected=lengths[name]=int(last)
            observed=0
        else:
            observed+=len(line.strip())
    require(lengths and observed==expected,"Truncated final sequence")
    return lengths


def annotation(lines,build,accession,lengths):
    counts=Counter()
    headers={}
    for line in lines:
        if line.startswith("#!"):
            key,value=line[2:].strip().split(None,1)
            require(headers.setdefault(key,value)==value,"Conflicting annotation header")
        elif not line.startswith("#"):
            fields=line.split("\t")
            require(len(fields)==9 and fields[0] in lengths and
                    1<=int(fields[3])<=int(fields[4])<=lengths[fields[0]],"Out-of-bounds feature")
            if fields[2]=="transcript":
                counts[fields[0]]+=1
    require(headers["genome-build"]==build and headers["genome-build-accession"]==accession
            and counts,"Unverified annotation build")
    return counts


def audit(refs,scan,out):
    info,table=verified(scan)
    require(info["commit"].startswith("077453f") and info["files"]==11177 and len(table)==6,
            "Wrong MAF audit")
    rows=[]
    hashes={}
    for sp,chroms,(build,acc),sums in zip(SPECIES,AUTOSOMES,BUILDS,SUMS,strict=True):
        prefix=sp.capitalize()+"."+build
        fa=refs/sp/(prefix+".dna.toplevel.fa.gz")
        gtf=refs/sp/(prefix+".113.gtf.gz")
        for path,expected in zip((fa,gtf),sums):
            hashes[path.name]=check(path,expected)
        with gzip.open(fa,"rb") as stream:
            lengths=sizes(stream,build)
        with gzip.open(gtf,"rt") as stream:
            counts=annotation(stream,build,acc,lengths)
        mapped={k[len(sp)+1:]:v for k,v in info["lengths"].items() if k.startswith(sp+".")}
        require(chroms<=mapped.keys() and all(counts[c]>0 for c in chroms),"Missing autosome")
        require(all(lengths.get(c)==n for c,n in mapped.items()),"MAF and FASTA axes differ")
        for name,n in sorted(lengths.items()):
            rows.append(dict(species=sp,assembly=acc,chrom=name,bases=n,autosome=int(name in chroms),
                             in_maf=int(name in mapped),transcripts=counts[name]))
    out.mkdir()
    save(out,rows,reference_hashes=hashes,scan=info["scores_sha256"],
         note="Ensembl 113 top-level FASTA and GTF. Exact axis sizes do not prove reciprocal mapping.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("refs","scan","out"):
        p.add_argument(key,type=Path)
    audit(**vars(p.parse_args()))
