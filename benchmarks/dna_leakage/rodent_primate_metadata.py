"""Audit only the liver metadata of GSE159815 before accessing tracks or labels."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re

from profile_panel import sha
from zsv import save

SOFT="2cd1570a5de07b782d07b21b7549aacb8331c478ac68732c8a3051a23c793cd0"
BUILDS={"Rattus norvegicus":"rn6","Macaca mulatta":"rheMac8","Mus musculus":"mm10"}
KEEP={"GSM4847921","GSM4847922","GSM4872663","GSM4872676"}


def individual(files):
    """Exclude pooled calls and IDR copies even if attributed to a GSM record."""
    candidates=[f for f in files if f.endswith(".bfilt.narrowPeak.gz") and
                not any(x in f.lower() for x in ("pooled","optimal_peak","idr."))]
    if len(candidates)>1:
        raise ValueError("Multiple individual tracks")
    return candidates[0] if candidates else ""


def extract(raw):
    for text in raw.split("^SAMPLE = ")[1:]:
        gsm=text.splitlines()[0]
        record=defaultdict(list)
        for line in text.splitlines():
            if line.startswith("!Sample_"):
                k,v=line[8:].split(" = ",1)
                record[k].append(v)
        def one(k):
            v,=record[k]
            return v
        meta={k.lower():v for k,v in (s.split(": ",1) for s in record["characteristics_ch1"])}
        if meta.get("tissue")!="liver":
            continue
        species=one("organism_ch1")
        build=BUILDS[species]
        if (gsm!=one("geo_accession") or one("library_strategy")!="ATAC-seq"
                or meta.get("sample type",meta.get("cell type"))!="bulk tissue"
                or one("instrument_model")!="Illumina NovaSeq 6000"):
            raise ValueError("Unexpected assay or sample type")
        processing=" ".join(record["data_processing"])
        name="Mmul_8.0.1" if build=="rheMac8" else build
        if not all(v in processing for v in (name,"MACS2","ENCODE","300000","150")):
            raise ValueError("Unexpected alignment or peak caller")
        links=" ".join(record["relation"])
        sample,=re.findall(r"SAMN\d+",links)
        sra,=re.findall(r"SRX\d+",links)
        files=[v.split("/")[-1] for k,values in record.items()
               if k.startswith("supplementary_file") for v in values if v.endswith(".narrowPeak.gz")]
        candidate=individual(files)
        status="exclude_mouse_treatment" if build=="mm10" else "exclude_pooled" if not candidate else "candidate"
        if status=="candidate" and not candidate.startswith(gsm+"_"):
            raise ValueError("Track accession mismatch")
        yield dict(gsm=gsm,biosample=sample,experiment=sra,species=species,assembly=build,
                   sex=meta["sex"],age=meta["age"],strain=meta.get("strain","unspecified"),
                   status=status,peak_files=len(files),individual=candidate if status=="candidate" else "")


def verify(rows,prior):
    if len(rows)!=7 or any(len({x[k] for x in rows})!=7 for k in ("gsm","biosample","experiment")):
        raise ValueError("Missing or repeated source record")
    selected=[r for r in rows if r["status"]=="candidate"]
    if {r["gsm"] for r in selected}!=KEEP or not KEEP.isdisjoint(prior):
        raise ValueError("Unexpected sample selection or prior accession")
    if Counter((r["assembly"],r["sex"]) for r in selected)!=Counter(
            (b,s) for b in ("rn6","rheMac8") for s in ("M","F")):
        raise ValueError("Missing sex or assembly")
    if len({r["individual"] for r in selected if r["individual"]})!=4:
        raise ValueError("Ambiguous track inventory")


def run(soft,out):
    if out.exists():
        raise FileExistsError(out)
    if sha(soft)!=SOFT:
        raise ValueError("Unexpected metadata snapshot")
    with gzip.open(soft,"rt",encoding="utf-8") as f:
        text=f.read()
    if text.count("^SAMPLE = ")!=33 or "^SERIES = GSE159815" not in text:
        raise ValueError("Unexpected series")
    rows=list(extract(text))
    prior=Path(__file__).with_name("liver_peaks.json")
    verify(rows,json.loads(prior.read_text()))
    out.mkdir()
    save(out,rows,series="GSE159815",soft=SOFT,previous=sha(prior),records=33,
         note="Metadata candidates. Track contents, donor independence and locus independence remain unverified.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("soft","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
