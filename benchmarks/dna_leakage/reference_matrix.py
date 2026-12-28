"""Coverage ledger from aggregate evidence. No implicit Cartesian execution."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path
from registry import MODELS,PLANNED,REFERENCE_PANEL


def read(data,name):
    f=data/name/"scores.tsv"
    if hashlib.sha256(f.read_bytes()).hexdigest()!=json.loads(f.with_name("manifest.json").read_text())["scores_sha256"]:
        raise ValueError(f"Bad digest for {name}")
    with f.open() as stream:
        return list(csv.DictReader(stream,delimiter="\t"))


def absent(source,task,model,method):
    if model=="alphagenome2_fold1":
        return "need compatible checkpoint, fold map and supported window"
    if source.startswith("promoters") and model in ("bpnet","chrombpnet"):
        return "binary overlap lacks a quantitative profile"
    if model=="chrombpnet" and source=="K562":
        return "requires appropriate cut profiles and bias controls"
    if source.startswith("promoters") and method in ("naive","hf_w7_t25","family") and model in ("nt_pre","nt_random","cad","cad_random"):
        return "pending head output in partial export"
    if source.startswith("promoters") and model in ("nt_pre","nt_random","cad","cad_random"):
        return "encoder export limited to original order and three source subsets"
    if model=="cis_elastic_net":
        return "no donor genotypes and linked expression in this benchmark"
    if model in REFERENCE_PANEL.get(task.split("_")[0],[]):
        return "reference architecture pending a compatible task adapter"
    if model in PLANNED["models"]:
        return "planned model outside current protocol"
    return "no registered evaluation in this source and task protocol"


def generate(data,partial=False):
    scored=Counter()
    fail=Counter()
    def add(source,task,model,method):
        scored[source,task,model,method]+=1
    for r in read(data,"matrix"):
        add("synthetic",r["task"],r["model"],r["method"])
    for task in ("atac","chip","mpra"):
        for r in read(data,task):
            if r["assay"]=="primary":
                add("K562",task,"legnet" if task=="mpra" else "bpnet",r["method"])
    for cohort in ("coding","fish_coding","nested_coding"):
        for r in read(data,cohort):
            if r["status"]=="ok":
                add(cohort,r["task"],r["model"],r["method"])
            else:
                fail[cohort,r["method"]]+=1
    for model in ("tissue_mlp","nt_pre","nt_random","cad","cad_random"):
        for path in (("y_tissue_mlp","y_sixty") if model=="tissue_mlp" else ("y_heads_"+model,)):
            if partial and not (data/path/"scores.tsv").exists():
                continue
            for r in read(data,path):
                if r["stage"]=="selected" and r["mode"]=="shared":
                    add("promoters_"+r["source"],r["assay"],model,r["method"])
    for r in read(data,"x_allocation"):
        if r["status"]=="short":
            fail["panel425_"+r["source"],r["method"]]+=1
    for m in ("naive","family","hf_w7_t45","hf_w7_t60"):
        for r in read(data,"x_"+m):
            if r["stage"]=="matched" and r["mode"]=="shared":
                add("panel425_"+r["source"],r["assay"],"tissue_mlp",m)
    for source in sorted({s for s,*_ in scored}):
        tasks=sorted({t for s,t,_,_ in scored if s==source})
        splits=sorted({m for s,_,_,m in scored if s==source}|{m for s,m in fail if s==source})
        for task,model,m in product(tasks,sorted(set(MODELS)|set(PLANNED["models"])),splits):
            n=scored[source,task,model,m]
            short=fail[source,m]
            reason="aggregate score rows" if n else (
                "allocation infeasible" if short else absent(source,task,model,m))
            yield source,task,model,m,n,short,reason


def run(data,out,partial=False):
    rows=list(generate(data,partial))
    with out.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n")
        writer.writerow(["source","task","model","split","scored_rows","failed_allocations","evidence_or_limit"])
        writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--partial",action="store_true",help="Permit missing head directories during a running experiment")
    run(**vars(p.parse_args()))
