"""Join the two published UC Davis livestock liver ATAC series at the animal level."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from livestock_metadata import LIVER

# Explicit crosswalk. Matching short names outside these studies is not sufficient.
OTHER = {
    "SAMEA4454667": ("SAMN16245416", "GSM4799621"),
    "SAMEA4455415": ("SAMN16245415", "GSM4799622"),
    "SAMEA4454612": ("SAMN16245414", "GSM4799623"),
    "SAMEA4454578": ("SAMN16245413", "GSM4799624"),
}


def identify(row):
    accession = row["sample_accession"]
    for original, (second, gsm) in OTHER.items():
        parent, alias, species, relationship = LIVER[original]
        animal = alias.split("_")[2]
        if accession == original:
            expected = ("PRJEB14330", alias)
        elif accession == second:
            expected = ("PRJNA665194", gsm)
            kind = "cattle" if species == "Bos taurus" else "pig"
            if row["sample_title"] != f"ATAC-seq from UC Davis FAANG {kind} liver rep {animal}":
                raise ValueError(f"Recheck donor attribution for {accession}")
        else:
            continue
        if (row["study_accession"], row["sample_alias"]) != expected:
            raise ValueError(f"Unexpected study or alias for {accession}")
        return dict(donor=parent, animal=animal, family=relationship, primary_accession=original)
    return None


def audit(paths):
    result = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                record = identify(row)
                if record is None:
                    if row["study_accession"] in ("PRJEB14330", "PRJNA665194") and (
                        row["sample_alias"].endswith("_Liv") or "liver" in row["sample_title"].lower()
                    ):
                        raise ValueError("Unmapped liver specimen in target studies")
                    continue
                result.append(dict(record, **{k: row[k] for k in
                    ("study_accession", "sample_accession", "experiment_accession", "run_accession")}))
    if len({r["run_accession"] for r in result}) != len(result):
        raise ValueError("Duplicate run in ATAC query")
    expected = Counter({k: 2 for k in LIVER})
    expected.update(second for second, _ in OTHER.values())
    if Counter(r["sample_accession"] for r in result) != expected:
        raise ValueError("Incomplete cross-study inventory")
    for accession in expected:
        if len({r["experiment_accession"] for r in result if r["sample_accession"] == accession}) != 1:
            raise ValueError("Unexpected experiments per specimen")
    return sorted(result, key=lambda x: (x["animal"], x["run_accession"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    rows = audit([args.folder/f"{name}_atac.tsv" for name in ("bovine", "pig")])
    with args.report.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
