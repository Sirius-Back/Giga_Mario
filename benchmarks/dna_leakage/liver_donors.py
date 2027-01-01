"""Reconcile E-MTAB-15542 file rows, ENA runs, libraries and donor labels without assay values."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from livestock_metadata import metadata
from refit_ledger import require

ASSEMBLY = {"Felis catus":"GCA_000181335.4", "Canis lupus familiaris":"GCA_014441545.1",
            "Ovis aries":"GCA_002742125.1", "Sus scrofa":"GCA_000003025.6"}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        names = next(csv.reader(f,delimiter="\t"))
        n = 0
        for i,k in enumerate(names):
            if k == "Derived Array Data File":
                names[i] = f"processed{n}"
                n += 1
        return list(csv.DictReader(f,fieldnames=names,delimiter="\t"))


def runs(files):
    groups = defaultdict(list)
    for r in files:
        groups[r["Comment[ENA_RUN]"]].append(r)
    for run, rows in groups.items():
        require(len(rows)==3 and {(r["Comment[READ_INDEX]"],r["Comment[READ_TYPE]"]) for r in rows}
                =={("read1","paired"),("read2","paired"),("index1","cell_barcode")}, "Incomplete run")
        for field in ("Source Name","Assay Name","Comment[BioSD_SAMPLE]","Comment[ENA_EXPERIMENT]",
                      "Comment[technical replicate group]","Characteristics[individual]",
                      "Characteristics[sex]","Characteristics[organism]","Comment[ENA_SAMPLE]",
                      "Characteristics[organism part]","Characteristics[developmental stage]",
                      "processed0","processed1"):
            require(len({r[field] for r in rows})==1, "Conflicting file metadata")
        yield run,rows[0]


def audit(folder):
    study = json.loads((folder/"E-MTAB-15542.json").read_text(encoding="utf8"))
    project, = ET.parse(folder/"PRJEB97111.xml").findall("PROJECT")
    require(project.get("accession")=="PRJEB97111" and project.get("alias")==study["accno"]=="E-MTAB-15542"
            and project.findtext("IDENTIFIERS/SECONDARY_ID")==study["section"]["links"][0][0]["url"],
            "Study link changed")
    processed, = [v for q in study["section"]["subsections"] if isinstance(q,dict)
                  and q["type"]=="Assays and Data" for v in q["subsections"] if v["type"]=="Processed Data"]
    filenames = [r["path"] for group in processed["files"] for r in group]
    protocol = (folder/"E-MTAB-15542.idf.txt").read_text(encoding="utf8")
    references = {"Felis catus":"Felis_catus_9.0", "Canis lupus familiaris":"ROS_Cfam_1.0",
                  "Ovis aries":"Oar_rambouillet_v1.0", "Sus scrofa":"Sscrofa11.1"}
    require(all(references[k]+", "+v in protocol for k,v in ASSEMBLY.items()), "Check reference assemblies")
    raw = read(folder/"PRJEB97111.tsv")
    ena = {r["run_accession"]:r for r in raw}
    files = read(folder/"E-MTAB-15542.sdrf.txt")
    units = dict(runs(files))
    require(len(raw)==len(ena)==len(units)==108 and set(ena)==set(units) and
            len({f["Scan Name"] for f in files})==len(files)==324, "Unexpected file roster")
    biosamples = defaultdict(list)
    for run,r in units.items():
        e = ena[run]
        sample = r["Comment[BioSD_SAMPLE]"]
        require(e["study_accession"]=="PRJEB97111" and e["sample_accession"]==sample
                and e["experiment_accession"]==r["Comment[ENA_EXPERIMENT]"]
                and e["sample_title"]==r["Source Name"] and e["library_strategy"]=="ATAC-seq"
                and e["library_layout"]=="PAIRED" and e["scientific_name"]==r["Characteristics[organism]"],
                "Run link changed")
        biosamples[sample].append(r)
    rows,outputs,libraries = [],[],[]
    for sample,group in sorted(biosamples.items()):
        alias,attrs = metadata(folder,sample)
        secondary = ET.parse(folder/(sample+".xml")).findtext("SAMPLE/IDENTIFIERS/SECONDARY_ID")
        require(attrs["organism part"]=="liver" and attrs["developmental stage"]=="adult","Wrong tissue or stage")
        for r in group:
            require(alias=="E-MTAB-15542:"+r["Source Name"] and r["Comment[ENA_SAMPLE]"]==secondary and
                    all(r[f"Characteristics[{k}]"]==attrs[k] for k in
                        ("organism","individual","sex","organism part","developmental stage")), "Changed donor")
        exp, = {r["Comment[ENA_EXPERIMENT]"] for r in group}
        tech, = {r["Comment[technical replicate group]"] for r in group}
        # SA215 appears as sa215 in assay names. Preserve sample and file IDs.
        raw_ids = {r["Assay Name"].split("_")[1] for r in group}
        libs = sorted(k.upper() for k in raw_ids)
        require(len(set(libs))==len(raw_ids) and sorted(alias.split("_")[3:])==libs, "Ambiguous library ID")
        processed_names, = {tuple(r[k] for k in ("processed0","processed1") if r[k]) for r in group}
        require(sorted(n.split(".")[0].split("_")[-1] for n in processed_names)==libs, "Library mismatch")
        outputs.extend(processed_names)
        libraries.extend(libs)
        rows.append(dict(sample=sample,experiment=exp,individual=attrs["individual"],sex=attrs["sex"],
                         species=attrs["organism"],assembly=ASSEMBLY[attrs["organism"]],technical_group=tech,
                         libraries=",".join(libs),runs=len(group)))
    require(len(rows)==10 and all(len({r[k] for r in rows})==10 for k in
            ("experiment","individual","technical_group")), "Recheck individual identities")
    require(Counter(outputs)==Counter(filenames) and len(libraries)==len(set(libraries))==12,
            "Repeated or missing library")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    rows=audit(args.folder)
    with args.out.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
