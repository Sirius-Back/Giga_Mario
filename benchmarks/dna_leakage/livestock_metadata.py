"""Cross-check liver ATAC run, specimen and parent links for PRJEB14330, without reads."""
import argparse
import csv
from datetime import date
from pathlib import Path
from xml.etree import ElementTree

# The relatedness assignments are from the methods in doi:10.1038/s41467-021-22100-8.
LIVER = {
    "SAMEA4454667": ("SAMEA4454765", "BTA_UCD_M08_Liv", "Bos taurus", "same_sire"),
    "SAMEA4455415": ("SAMEA4455463", "BTA_UCD_M22_Liv", "Bos taurus", "same_sire"),
    "SAMEA4454612": ("SAMEA4454604", "SSC_UCD_P348_Liv", "Sus scrofa", "littermates"),
    "SAMEA4454578": ("SAMEA4454592", "SSC_UCD_P350_Liv", "Sus scrofa", "littermates"),
}


def metadata(folder, accession):
    root = ElementTree.parse(folder / (accession+".xml"))
    sample, = root.findall("SAMPLE")
    if sample.get("accession") != accession:
        raise ValueError("Wrong BioSample")
    attrs = {}
    for item in sample.iter("SAMPLE_ATTRIBUTE"):
        tag = item.findtext("TAG").lower()
        value = item.findtext("VALUE")
        if tag == "animal age at collection" and item.findtext("UNITS") != "month":
            raise ValueError("Unknown age units")
        if tag == "sample has part":
            attrs.setdefault(tag, set()).add(value)
        elif tag in attrs and attrs[tag] != value:
            raise ValueError(f"Conflicting metadata for {tag}")
        else:
            attrs[tag] = value
    return sample.get("alias"), attrs


def timing(birth, collection, reported):
    days = (date.fromisoformat(collection) - date.fromisoformat(birth)).days
    if days <= 0 or reported <= 0:
        raise ValueError("Nonpositive age")
    return days, int(abs(days / 30.4375 - reported) > 1)


def audit(folder):
    with (folder/"PRJEB14330_alias.tsv").open(encoding="utf-8", newline="") as f:
        runs = [r for r in csv.DictReader(f, delimiter="\t") if r["library_strategy"] == "ATAC-seq"]
    liver = [r for r in runs if r["sample_alias"].endswith("_Liv") or r["sample_accession"] in LIVER]
    if (len(runs) != 46 or len(liver) != 8 or {r["sample_accession"] for r in liver} != set(LIVER)
            or len({r["run_accession"] for r in liver}) != 8 or len({r["experiment_accession"] for r in liver}) != 4):
        raise ValueError("Recheck experiment and sample inventory")
    for name, (parent, alias, species, relationship) in LIVER.items():
        subset = sorted((r for r in liver if r["sample_accession"] == name), key=lambda r:r["run_accession"])
        specimen, s = metadata(folder, name)
        _, animal = metadata(folder, parent)
        if (specimen != alias or s["sample derived from"] != parent or name not in animal["sample has part"]
                or s["organism part"] != "lobe of liver" or s["organism"] != species or animal["organism"] != species
                or animal["sex"] != "male" or s["developmental stage"] != "adult"):
            raise ValueError("Unexpected specimen or donor")
        if len(subset) != 2 or len({r["experiment_accession"] for r in subset}) != 1:
            raise ValueError("Unexpected technical split")
        for r in subset:
            if (r["sample_alias"] != alias or r["scientific_name"] != species or r["study_accession"] != "PRJEB14330"
                    or r["library_layout"] != "PAIRED" or r["instrument_model"] != "NextSeq 500"
                    or int(r["read_count"]) <= 0 or int(r["base_count"]) != 80*int(r["read_count"])):
                raise ValueError("Unexpected sequencing metadata")
        collected, born = s["specimen collection date"], animal["birth date"]
        months = int(s["animal age at collection"])
        days, conflict = timing(born, collected, months)
        yield dict(sample=name, alias=alias, donor=parent, species=species, within_species=relationship,
                   born=born, collected=collected, months=months, days=days, discrepancy=conflict,
                   experiment=subset[0]["experiment_accession"], runs=",".join(r["run_accession"] for r in subset),
                   read_count=sum(int(r["read_count"]) for r in subset))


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
