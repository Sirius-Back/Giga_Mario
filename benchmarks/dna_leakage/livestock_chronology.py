"""Reconcile cattle liver ENA record identities and dates before opening measurements."""
import argparse
import csv
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

from livestock_metadata import LIVER, metadata, timing

EXPERIMENTS = {
    "SAMEA4454667": (("ERX1534654", "ERR1464177"), ("ERX3937059", "ERR3929459", "ERR3929460")),
    "SAMEA4455415": (("ERX1534655", "ERR1464178"), ("ERX3937067", "ERR3929461", "ERR3929462")),
}


def record(folder, accession, kind):
    item, = ET.parse(folder/(accession+".xml")).findall(kind)
    if item.get("accession") != accession:
        raise ValueError("Unexpected accession")
    return item


def chronology(collected, prepared, sequenced):
    c, p, s = map(date.fromisoformat, (collected, prepared, sequenced))
    return dict(prep_days=(p-c).days, seq_days=(s-c).days, conflict=int(not c <= p <= s))


def experiment(folder, specimen, secondary, collected, assay, ids):
    exp, *runs = ids
    for run in runs:
        link, = record(folder, run, "RUN").findall("EXPERIMENT_REF")
        if link.get("accession") != exp:
            raise ValueError("Run linked to another experiment")
    e = record(folder, exp, "EXPERIMENT")
    if (e.findtext("STUDY_REF/IDENTIFIERS/SECONDARY_ID") != "PRJEB14330"
            or e.findtext("DESIGN/LIBRARY_DESCRIPTOR/LIBRARY_STRATEGY") != assay):
        raise ValueError("Unexpected project or assay")
    desc, = e.findall("DESIGN/SAMPLE_DESCRIPTOR")
    sample = desc.get("accession")
    if assay == "RNA-Seq":
        # The ERS copy omits the age unit. Only the BioSample supplies age.
        ers = record(folder,sample,"SAMPLE")
        collection = {a.findtext("VALUE") for a in ers.iter("SAMPLE_ATTRIBUTE")
                      if a.findtext("TAG")=="specimen collection date"}
        if (desc.findtext("IDENTIFIERS/EXTERNAL_ID[@namespace='BioSample']") != specimen
                or ers.get("alias") != specimen
                or collection != {collected}):
            raise ValueError("RNA specimen mismatch")
    elif not secondary or sample != secondary:
        raise ValueError("ATAC specimen mismatch")
    dates = []
    for field in ("library preparation date", "sequencing date"):
        values = {a.findtext("VALUE") for a in e.iter("EXPERIMENT_ATTRIBUTE") if a.findtext("TAG")==field}
        value, = values
        dates.append(value)
    return dict(assay=assay, experiment=exp, runs=",".join(runs), descriptor=sample,
                prepared=dates[0], sequenced=dates[1], **chronology(collected,*dates))


def audit(folder):
    for specimen, pair in EXPERIMENTS.items():
        parent, alias, species, _ = LIVER[specimen]
        name, s = metadata(folder,specimen)
        _, animal = metadata(folder,parent)
        if (name != alias or species != s["organism"] or animal["organism"] != species
                or s["sample derived from"] != parent or specimen not in animal["sample has part"]):
            raise ValueError("Unexpected donor")
        collected = s["specimen collection date"]
        born = animal["birth date"]
        age = int(s["animal age at collection"])
        days, warning = timing(born,collected,age)
        secondary = record(folder,specimen,"SAMPLE").findtext("IDENTIFIERS/SECONDARY_ID")
        for assay, ids in zip(("RNA-Seq","ATAC-seq"),pair,strict=True):
            yield dict(specimen=specimen, donor=parent, born=born, collected=collected,
                       months=age, days=days, age_warning=warning,
                       **experiment(folder,specimen,secondary,collected,assay,ids))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    rows = list(audit(args.folder))
    with args.report.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
