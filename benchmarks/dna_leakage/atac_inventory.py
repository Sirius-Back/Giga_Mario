"""Pre-outcome attrition audit for the prospective adult ATAC replication."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

SEARCH="https://www.encodeproject.org/search/?type=Experiment&assay_title=ATAC-seq&status=released&format=json&limit=all"
TERMS=SEARCH+"&field=accession&field=biosample_ontology.term_id&field=biosample_ontology.term_name"
SPECIES={"Mus musculus":"mm10","Homo sapiens":"GRCh38"}
FLAGS={"ERROR","NOT_COMPLIANT"}


def candidate(r,kind):
    samples=[a["library"]["biosample"] for a in r["replicates"]]
    sp={s["organism"]["scientific_name"] for s in samples}
    if (r["biosample_ontology"]["classification"]!=kind or len(sp)!=1 or
        not sp.issubset(SPECIES) or not all(s.get("life_stage")=="adult" for s in samples)):
        return None
    return next(iter(sp))


def qualifying_files(r,sp):
    return [f["accession"] for f in r["files"]
            if f["status"]=="released" and f.get("assembly")==SPECIES[sp]
            and f.get("output_type")=="IDR thresholded peaks" and f.get("file_format_type")=="narrowPeak"
            and len(set(f.get("biological_replicates") or []))>=2 and not FLAGS.intersection(f.get("audit",{}))]


def screen(search,details):
    graph=search["@graph"]
    if (len(graph)!=search["total"] or len({r["accession"] for r in graph})!=len(graph)
        or any(r["assay_title"]!="ATAC-seq" or r["status"]!="released" for r in graph)):
        raise ValueError("Incomplete search or invalid assay")
    records=[]
    for kind in ("tissue","primary cell"):
        adult=[(r,candidate(r,kind)) for r in graph if candidate(r,kind)]
        # Detail retrieval is only needed for adult mouse tissues and potential matches.
        # The primary-cell sensitivity is separate and starts after experiment QC.
        if kind=="primary cell":
            adult=[(r,sp) for r,sp in adult if not FLAGS.intersection(r.get("audit",{}))]
        required={r["biosample_ontology"]["term_id"] for r,sp in adult if sp=="Mus musculus"}
        human={r["biosample_ontology"]["term_id"] for r,sp in adult if sp=="Homo sapiens"}
        for r,sp in adult:
            name=r["biosample_ontology"]["term_id"]
            if name not in required or (kind=="primary cell" and name not in human):
                continue
            accession=r["accession"]
            d=details[accession]
            if (d["accession"]!=accession or d["status"]!="released" or d["assay_title"]!="ATAC-seq"
                or candidate(d,kind)!=sp or d["biosample_ontology"]["term_id"]!=name):
                raise ValueError("Inconsistent experiment")
            problems=FLAGS.intersection(d.get("audit",{}))
            categories={item["category"] for k in problems for item in d["audit"][k]}
            files=qualifying_files(d,sp)
            records.append(dict(kind=kind,term=name,name=d["biosample_ontology"]["term_name"],
                                species=sp,experiment=accession,flags="|".join(sorted(problems)),
                                causes="|".join(sorted(categories)),warnings=len(d.get("audit",{}).get("WARNING",[])),
                                pooled_files="|".join(sorted(files)),passes=int(not problems and bool(files))))
    for r in records:
        r["other_species"]=sum(s["species"]!=r["species"] and (s["kind"],s["term"])==(r["kind"],r["term"])
                               for s in records)
    counts=Counter((k,candidate(r,k)) for r in graph for k in ("tissue","primary cell") if candidate(r,k))
    pairs={k:len(set.intersection(*[{r["term"] for r in records if r["kind"]==k and r["species"]==sp and r["passes"]}
                                     for sp in SPECIES])) for k in ("tissue","primary cell")}
    return records,dict(total=len(graph),tissue=sum(r["biosample_ontology"]["classification"]=="tissue" for r in graph),
                        adult={k+" "+sp:n for (k,sp),n in counts.items()},possible_terms=pairs)


def run(root,out):
    inputs={}
    pins=json.loads(Path(__file__).with_suffix(".json").read_text())
    for name,pin in pins.items():
        data=(root/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=pin:
            raise ValueError("Metadata digest "+name)
        inputs[Path(name).stem]=json.loads(data)
    search=inputs.pop("all")
    terms=inputs.pop("terms")
    lookup={r["accession"]:r["biosample_ontology"] for r in terms["@graph"]}
    if len(lookup)!=terms["total"] or set(lookup)!={r["accession"] for r in search["@graph"]}:
        raise ValueError("Incomplete ontology response")
    for r in search["@graph"]:
        o=lookup[r["accession"]]
        if o["term_name"]!=r["biosample_ontology"]["term_name"] or not o.get("term_id"):
            raise ValueError("Inconsistent tissue identifier")
        r["biosample_ontology"]["term_id"]=o["term_id"]
    rows,summary=screen(search,inputs)
    out.mkdir()
    with (out/"experiments.tsv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:r["experiment"]))
    (out/"summary.json").write_text(json.dumps(dict(**summary,search=SEARCH,terms=TERMS,sha256=pins),indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
