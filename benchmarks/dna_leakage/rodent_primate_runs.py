"""Reconcile ENA and SRA read-pair metadata for each nominated liver sample."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

from intervention import verified
from rodent_primate_metadata import KEEP, SOFT
from tissue_data import check
from zsv import save

META="a1bcfe282e5774d53ef805ecaa6982752317889899fecec42aac54702b7f2fa4"
ENA="dde9595c3a9523ef448b92eb0c496cf8ed263e5e42992c350639f13253094f93"
SRA="02ce87c21ea4cb9aa7743f5936157a3c7473baf9c149abe8517e3aea1bfcda03"


def reconcile(selected,ena,sra):
    by_run={x["Run"]:x for x in sra}
    if len(by_run)!=len(sra) or not selected:
        raise ValueError("Repeated SRA run or empty cohort")
    buckets=defaultdict(list)
    files=set()
    for x in ena:
        experiment=x["experiment_accession"]
        if experiment not in selected:
            continue
        row=selected[experiment]
        run=x["run_accession"]
        ref=by_run.pop(run,None)
        if ref is None:
            raise ValueError("Missing or repeated ENA run")
        pairs,bases=int(x["read_count"]),int(x["base_count"])
        if pairs<=0 or bases<=0 or bases%pairs:
            raise ValueError("Invalid spot totals")
        fields=dict(Experiment=experiment,BioSample=row["biosample"],SampleName=row["gsm"],
                    LibraryStrategy="ATAC-seq",LibraryLayout="PAIRED",Model="Illumina NovaSeq 6000",
                    ScientificName=row["species"],BioProject="PRJNA670507",spots=str(pairs),
                    spots_with_mates=str(pairs),bases=str(bases),avgLength=str(bases//pairs))
        if (any(ref[k]!=v for k,v in fields.items()) or x["library_layout"]!="PAIRED"
                or x["sample_accession"]!=ref["BioSample"] or x["instrument_model"]!=ref["Model"]
                or x["scientific_name"]!=row["species"]):
            raise ValueError("Source discrepancy")
        checks=x["fastq_md5"].split(";")
        if len(checks)!=2 or checks[0]==checks[1] or any(len(d)!=32 or d in files for d in checks):
            raise ValueError("Unresolved or duplicate file fingerprints")
        files.update(checks)
        buckets[experiment].append((run,pairs,bases))
    if by_run or set(buckets)!=set(selected):
        raise ValueError("Missing experiment or orphan run")
    result=[]
    for experiment in sorted(buckets):
        group=sorted(buckets[experiment])
        lengths={b//p for run,p,b in group}
        if len(lengths)!=1:
            raise ValueError("Different mean lengths within one sample")
        meta=selected[experiment]
        result.append(dict(gsm=meta["gsm"],experiment=experiment,assembly=meta["assembly"],
                           sex=meta["sex"],age=meta["age"],runs=len(group),
                           accessions=",".join(r[0] for r in group),pairs=sum(r[1] for r in group),
                           bases=sum(r[2] for r in group),mean_bases_per_pair=lengths.pop()))
    return result


def run(metadata,sources,out):
    if out.exists():
        raise FileExistsError(out)
    info,roster=verified(metadata)
    if info["soft"]!=SOFT or info["scores_sha256"]!=META:
        raise ValueError("Different sample roster")
    check(sources/"runinfo.tsv",ENA,"sha256")
    check(sources/"ncbi.csv",SRA,"sha256")
    selected={r["experiment"]:r for r in roster if r["status"]=="candidate"}
    if {r["gsm"] for r in selected.values()}!=KEEP:
        raise ValueError("Cohort mismatch")
    with (sources/"runinfo.tsv").open() as e,(sources/"ncbi.csv").open() as s:
        rows=reconcile(selected,list(csv.DictReader(e,delimiter="\t")),list(csv.DictReader(s)))
    out.mkdir()
    save(out,rows,ena=ENA,sra=SRA,metadata=META,
         note="Paired spots per experiment before filtering. The two mates need not have equal length.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("metadata","sources","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
