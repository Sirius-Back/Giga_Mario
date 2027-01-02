"""Make a private input snapshot and verify staged aggregate reports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root,dest):
    dest.mkdir(parents=True,exist_ok=False)
    bench=root/"Giga_Mario_bench"
    raw=root/"realistic_panel"
    search=bench/"examples/leakage_search"
    paired=search/"out_splits50k"
    files=[bench/"LICENSE",bench/"examples/locked/run.py",bench/"src/giga_mario_bench/bench/data/random_cds.py",
           raw/"runs/summary.json",paired/"records.jsonl",paired/"panel.json",paired/"fold.csv",
           paired/"splits/hashfrag/hashfrag_work/hashFrag.homologous_groups.tsv",
           search/"out_reverse/summary.json"]
    for folder,pattern in ((search,"*.py"),(search/"out_site","*.json"),(paired,"models*/summary.json"),
        (paired,"splits_hashfrag_ratios/*/split.csv"),(raw,"*.py"),(raw/"panels","*.jsonl"),
        (raw/"raw","*"),(raw/"runs","*/fold.csv"),(raw/"runs","*/id.csv"),
        (raw/"runs","*/stratification.csv"),(raw/"runs","*/splits/*/split.csv"),
        (raw/"runs","*/splits/*/sbs_assignment.csv"),(raw/"runs","*/splits/mmseqs/mmseqs_work/clu_cluster.tsv")):
        files.extend(p for p in folder.glob(pattern) if p.is_file())
    for name in ("realistic-seq2site-splits","homology-leakage-seq2site-update"):
        files.extend((root/"report-staging"/name/"downloads").glob("*.csv"))
    sha={}
    for path in sorted(set(files)):
        rel=path.relative_to(root)
        (dest/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest/rel)
        sha[str(rel)]=digest(path)
    meta=dict(inputs=sha,python=platform.python_version(),
              bench_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=bench,text=True).strip(),
              scope="Private working snapshot. Historical environment incomplete.")
    (dest/"snapshot.json").write_text(json.dumps(meta,indent=2)+"\n")


def verify(root,out):
    inputs=json.loads((root/"snapshot.json").read_text())["inputs"]
    for name,expected in inputs.items():
        if digest(root/name)!=expected:
            raise ValueError(f"Digest failed: {name}")
    search=root/"Giga_Mario_bench/examples/leakage_search"
    paired=search/"out_splits50k"
    raw=root/"realistic_panel"
    def read(path):
        return json.loads(path.read_text())
    def extract(obj,model):
        if model=="nearest_neighbor":
            return {k:v["f1"] for k,v in obj["nearest_neighbor"].items() if isinstance(v,dict)}
        entries=obj if isinstance(obj,list) else obj["models"]
        entry,=[r for r in entries if r["model"]==model]
        return entry["scores"]
    real=read(raw/"runs/summary.json")
    results={}
    for path in sorted((root/"report-staging").glob("*/downloads/*.csv")):
        with path.open() as f:
            rows=list(csv.DictReader(f))
        count=0
        for row in rows:
            model=row["model"]
            if "task" in row:
                task=row["task"]
                obj=read(search/"out_reverse/summary.json" if task=="reverse" else search/"out_site"/(task+".json"))
                scores=extract(obj,model)
            elif row.get("damage"):
                scores=real[row["panel"]+"_"+row["damage"]]["splits"][row["split"]]["models"][model]
            else:
                folder="models_hashfrag_ratios" if "panel" in row else "models"
                scores=extract(read(paired/folder/"summary.json")[row["split"]],model)
            for key in ["train","val","test","zsv","val_minus_zsv"]:
                if key in row:
                    expected=scores[key] if key!="val_minus_zsv" else scores["val"]-scores["zsv"]
                    if not abs(float(row[key])-expected)<1e-10:
                        raise ValueError((path,row,key,expected))
                    count+=1
        results[str(path.relative_to(root))]=dict(rows=len(rows),values=count)
    if sum(r["rows"] for r in results.values())!=222:
        raise ValueError("Report count changed")
    subprocess.run([sys.executable,str(Path(__file__).with_name("audit.py")),
                    "--paired",str(paired),"--realistic",str(raw),"--out",str(out)],check=True)
    (out/"report_check.json").write_text(json.dumps(results,indent=2)+"\n")
    print(len(inputs),results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",type=Path)
    p.add_argument("--snapshot",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.capture:
        snapshot(args.capture,args.snapshot)
    verify(args.snapshot,args.out)
