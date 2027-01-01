"""Compare public liver atlas metadata across assays, without opening any measurements."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from refit_ledger import require

STUDIES = (15509, *range(15538,15554))
LINK = {15539:"multi_atac",15550:"multi_rna",15540:"atac",15542:"atac",15546:"atac",
        15509:"rna",15543:"rna",15544:"rna",15547:"rna",15548:"rna",15549:"rna",15538:"bulk"}
KINDS = {"multi_atac":"scATAC-seq","atac":"scATAC-seq","bulk":"RNA-seq of coding RNA",
         "rna":"single nucleus RNA sequencing","multi_rna":"single nucleus RNA sequencing"}


def taxon(species):
    return "Gorilla gorilla" if species=="Gorilla gorilla gorilla" else species


def donors(records):
    sources, runs, samples, identities = {}, {}, {}, {}
    for r in records:
        species, donor, sex, part = [r[f"Characteristics[{key}]"].strip()
                                     for key in ("organism","individual","sex","organism part")]
        species=taxon(species)
        require(species!="Homo sapiens" and part=="liver" and sex in ("male","female")
                and donor.lower() not in ("","unknown","not available","not collected"), "Unresolved sample")
        sample,source,run = [r[k] for k in ("Comment[BioSD_SAMPLE]","Source Name","Comment[ENA_RUN]")]
        value=(species,donor,sex)
        require(source and sample and run and sources.setdefault(source,value)==value
                and samples.setdefault(sample,source)==source and runs.setdefault(run,sample)==sample
                and identities.setdefault(value,source)==source, "Recheck individual and library links")
    require(len(sources)==len(samples)==len(identities), "Ambiguous sample mapping")
    return set(identities)


def audit(folder):
    roster, studies, file_counts, traits = defaultdict(set),defaultdict(set),{},{}
    for n in STUDIES:
        acc=f"E-MTAB-{n}"
        info=json.loads((folder/(acc+".json")).read_bytes())
        require(info["accno"]==acc,"Wrong study")
        s=info["section"]
        attrs=s["attributes"]
        kind, = [a["value"] for a in attrs if a["name"]=="Study type"]
        species={taxon(a["value"]) for a in attrs if a["name"]=="Organism"}
        count, = [int(a["value"]) for z in s["subsections"] if isinstance(z,dict) and z["type"]=="Samples"
                  for a in z["attributes"] if a["name"]=="Sample count"]
        file_counts[acc]=count
        for sp in species:studies[sp].add(n)
        if n not in LINK:
            require(kind.startswith("spatial transcriptomics") or "Homo sapiens" in species,
                    "Unclassified assay")
            continue
        mode=LINK[n]
        require(kind==KINDS[mode] and "Homo sapiens" not in species, "Unexpected assay")
        with (folder/(acc+".sdrf.txt")).open(encoding="utf-8-sig",newline="") as f:
            identities=donors(csv.DictReader(f,delimiter="\t"))
        require(len(identities)==count and {q[0] for q in identities}==species,"Sample summary mismatch")
        for sp,donor,sex in identities:
            traits.setdefault((sp,donor),set()).add(sex)
            roster[sp,mode].add((donor,sex))
    require(len(studies)==17 and len(file_counts)==17,"Changed atlas coverage")
    # A previous mouse study is a separate sensitivity check. Never add it to the atlas.
    with (folder/"E-MTAB-12180.sdrf.txt").open(encoding="utf-8-sig",newline="") as f:
        extra=donors(csv.DictReader(f,delimiter="\t"))
    require(len(extra)==4 and {v[0] for v in extra}=={"Mus musculus"},"Changed external mouse panel")
    previous={(donor,sex) for _,donor,sex in extra}
    for sp,ids in sorted(studies.items()):
        record=dict(species=sp,studies=",".join(map(str,sorted(ids))))
        if sp=="Homo sapiens":
            yield dict(record,atac=file_counts["E-MTAB-15541"],rna="",bulk="",paired="",paired_bulk="",conflicts="",
                       multiome="",external_mouse="",scope="study count only")
            continue
        a,r,b,m=[roster[sp,k] for k in ("atac","rna","bulk","multi_atac")]
        require(m==roster[sp,"multi_rna"] and not (m and (a or r)),"Check multiome pairing")
        conflicts=sum(len(sexes)>1 for (species,_),sexes in traits.items() if species==sp)
        for group in (a,r,b,m):
            require(len({label for label,sex in group})==len(group),"Conflicting label within assay")
        yield dict(record,conflicts=conflicts,atac=len(a),rna=len(r),bulk=len(b),paired=len(a&r),paired_bulk=len(a&b),
                   multiome=len(m),external_mouse=len(a&previous) if sp=="Mus musculus" else "",scope="metadata labels")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    rows=list(audit(args.folder))
    with args.out.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
