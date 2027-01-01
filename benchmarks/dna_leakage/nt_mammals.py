"""Check versioned mammal accessions and public dataset roles for E-MTAB-15542."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
from urllib.parse import urlparse

from liver_donors import ASSEMBLY
from nt_corpus import BUILDER, INPUTS, REVISIONS, accessions, split
from refit_ledger import require

REPORTS={
    "GCA_000003025.6":"a10788366be1ba28d5e655a842395c097cc48eeaddf249b1705c4f9227cb0a44",
    "GCA_000181335.4":"a40f8357e21a848e4768f774a91cb1567351dd12f79bc03fc28592697efa8ebe",
    "GCA_002742125.1":"c9d86fe50c426ba62f090bd6d4a087fc2215693f632ac7ffbd9ca31003077aa3",
    "GCA_014441545.1":"ff37e0befd9afe39cc56efc7d4a3a54e5cdc13c5e323fa881b783e9bff28c137",
}


def refseq(report,expected):
    def field(name):
        prefix="# "+name+" assembly accession:"
        value,=(s[len(prefix):].strip() for s in report.splitlines() if s.startswith(prefix))
        return value
    value=field("RefSeq")
    require(field("GenBank")==expected and re.fullmatch(r"GCF_\d+\.\d+",value),
            "Wrong assembly pair")
    return value


def snapshot(original,urls,current,targets):
    require(len(original)==len(set(original)) and len(current)==len(set(current))
            and set(current)<=set(original),"Unknown or repeated accession")
    position={key:i for i,key in enumerate(current,1)}
    records={}
    for key,url in zip(original,urls,strict=True):
        parts=urlparse(url).path.split("/")
        require(parts[1:3]==["genomes","refseq"] and any(s.startswith(key+"_") for s in parts[5:]),"Unexpected source path")
        if parts[3]=="vertebrate_mammalian":
            records[key]=parts[4]
    for key,name,genbank in [(k,v,"") for k,v in records.items()]+targets:
        i=position.get(key)
        yield dict(kind="cohort" if genbank else "inventory",name=name,genbank=genbank,
                   refseq=key,position=i or "",total=len(current),
                   role=split(len(current),i) if i else "absent",checkpoint_use="unknown")


def run(folder,reports,out):
    for name in ("original_urls.csv","urls.txt","release_urls.txt",BUILDER,"release_"+BUILDER):
        require(hashlib.sha256((folder/name).read_bytes()).hexdigest()==INPUTS[name],"Changed NT source")
    targets=[]
    for species,key in sorted(ASSEMBLY.items()):
        report=reports/(key+"_assembly_report.txt")
        require(hashlib.sha256(report.read_bytes()).hexdigest()==REPORTS[key],"Changed assembly report")
        targets.append((refseq(report.read_text(),key),species,key))
    original=folder/"original_urls.csv"
    rows=[]
    for label,file in (("release","release_urls.txt"),("updated","urls.txt")):
        for record in snapshot(accessions(original),original.read_text().splitlines(),
                               accessions(folder/file),targets):
            rows.append(dict(snapshot=label,revision=REVISIONS[label],**record))
    with out.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","reports","out"):p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
