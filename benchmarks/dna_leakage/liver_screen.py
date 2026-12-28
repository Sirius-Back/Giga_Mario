"""Audit GEO sample metadata without retrieving or looking at peak labels."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import re


def soft(path):
    data=defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("!") and " = " in line:
            key,value=line[1:].split(" = ",1)
            data[key].append(value)
    return data


def one(values):
    value,=values
    return value


def entry(series,gsm,s):
    human=series=="GSE164870"
    organism,build=("Homo sapiens","hg19") if human else ("Mus musculus","mm9")
    fields=dict(item.split(": ",1) for item in s["Sample_characteristics_ch1"])
    if (one(s["Sample_geo_accession"])!=gsm or series not in s["Sample_series_id"]
        or fields["tissue"]!="liver" or one(s["Sample_library_strategy"])!="ATAC-seq"
        or one(s["Sample_organism_ch1"])!=organism):
        raise ValueError("Unexpected accession or assay")
    builds=set(re.findall(r"\b(?:mm\d+|hg\d+|GRC[hm]\d+)\b"," ".join(s["Sample_data_processing"])))
    if builds!={build}:
        raise ValueError("Build mismatch")
    age=int(fields["age" if human else "age (months)"])
    title=one(s["Sample_title"])
    unit=title if human else re.fullmatch(r"(m\d+) (?:Young|Old) Rep\d+ ATAC",title).group(1)
    files=[one(v) for k,v in s.items() if k.startswith("Sample_supplementary_file_")]
    peak=one(f for f in files if f.endswith((".narrowPeak.gz",".bed.gz")))
    signal=one(f for f in files if f.endswith((".bw",".bigWig")))
    return dict(series=series,gsm=gsm,build=build,unit=unit,age=age,years=int(human),
                sex=fields["Sex"].lower(),candidate=int(age>=18 if human else age==6),
                peak=peak,signal=signal)


def run(root,out):
    result=[]
    for series,n in (("GSE164870",20),("GSE243630",8)):
        parent=soft(root/(series+".txt"))
        ids=parent["Series_sample_id"]
        if len(ids)!=n or len(set(ids))!=n:
            raise ValueError("Check series completeness")
        unit={}
        for gsm in sorted(ids):
            path=root/(gsm+".txt")
            r=entry(series,gsm,soft(path))
            key=r["unit"]
            if (series=="GSE164870" and key in unit) or unit.setdefault(key,r["age"])!=r["age"]:
                raise ValueError("Ambiguous unit")
            result.append(dict(**r,metadata_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        keep=[x for x in result if x["series"]==series and x["candidate"]]
        print(series,n,len(keep),len(set(x["unit"] for x in keep)))
    with out.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=result[0],delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
