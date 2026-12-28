"""Reproduce the rare-stratum failures and qualify fresh chr22 splits."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import subprocess

from audit import read_panel,read_assignments
from quota import allocate_checked
from windows import LEVELS
from zsv import save,integrity,canonical


def allocate(groups,rec,held,method,level,archive,out):
    from src.splits.sbs.assign import aggregate_stratification_per_fold
    dev = {i:g for i,g in groups.items() if i not in held}
    if set(dev)!=set(rec)-held:
        raise ValueError("ID mismatch")
    members = defaultdict(list)
    # Tied categorical modes depend on first occurrence. The historical adapter
    # visited IDs in the input panel order. New runs use stable sorted IDs.
    for i in (rec if archive else sorted(dev)):
        if i in dev:
            members[dev[i]].append(i)
    strata = aggregate_stratification_per_fold(members,{i:{"role":r["role"]} for i,r in rec.items()})
    smallest = min(Counter(strata.values()).values())
    roles,info = allocate_checked(dev,42,(.81,.1,.09),strata,
                                  {i:int(any(rec[i]["sites"])) for i in dev})
    row = dict(level=level,method=method,archive=int(archive),smallest_stratum=smallest,
               **info,val_kin="",test_kin="",zsv_n=len(held),zsv_exact_rc="",zsv_kin="")
    if roles:
        roles.update(dict.fromkeys(held,"zsv"))
        stats = integrity({i:r["sequence"] for i,r in rec.items()},
                          {i:r["pair_id"] for i,r in rec.items()},roles,require_clean=not archive)
        for k in ("val_kin","test_kin","zsv_exact_rc","zsv_kin"):
            row[k] = stats[k]
        if archive:
            row.update(status="diagnostic",reason="legacy_zsv")
        else:
            (out/f"{level}_{method}.csv").write_text("ID|train_test|fold\n"+"".join(
                f"{i}|{roles[i]}|{dev.get(i,'zsv')}\n" for i in rec))
    return row


def clusters(path):
    lines = [line.split("\t") for line in path.read_text().splitlines()]
    result = {i:g for g,i in lines}
    if len(result)!=len(lines):
        raise ValueError("Duplicate MMseqs cluster member")
    return result


def run(root,old,windows,out):
    out.mkdir(parents=True,exist_ok=False)
    rows = []
    for level in LEVELS:
        prefix = "human_chr22_"+level
        run = old/"runs"/prefix
        raw,_ = read_panel(old/"panels"/f"human_chr22_damage_{level}.jsonl")
        with (run/"fold.csv").open() as f:
            held = {r["ID"] for r in csv.DictReader(f,delimiter="|") if r["fold"]=="zsv"}
        with (run/"id.csv").open() as f:
            if [r["ID"] for r in csv.DictReader(f)]!=list(raw):
                raise ValueError("ID order drift")
        archive = run/"splits"
        groups = clusters(archive/"mmseqs/mmseqs_work/clu_cluster.tsv")
        if set(groups)!=set(raw):
            raise ValueError("Archive IDs differ")
        rows.append(allocate(groups,raw,held,"mmseqs",level,True,out))
        for name in ("gc","kmer"):
            with (archive/name/"sbs_assignment.csv").open() as f:
                groups = {r["region"]:r["fold"] for r in csv.DictReader(f,delimiter="|")}
            rows.append(allocate(groups,raw,held,name,level,True,out))
        rec,_ = read_panel(root/"panels"/f"human_chr22_damage_{level}.jsonl")
        labels,_ = read_assignments(windows/(prefix+"_component")/"split.csv")
        held = {i for i in labels if labels[i]=="zsv"}
        owners,rep = {},{}
        for i in sorted(set(rec)-held):
            rep[i] = owners.setdefault(canonical(rec[i]["sequence"]),i)
        path = out/f"{level}.fa"
        path.write_text("".join(f">{i}\n{rec[i]['sequence']}\n" for i in owners.values()))
        for ident,cov in ((.8,0.),(.8,.8),(.9,.8)):
            name = f"mmseqs_{ident}_{cov}"
            base = out/f"{level}_{name}"
            with base.with_suffix(base.suffix+".log").open("w") as log:
                subprocess.run(["mmseqs","easy-cluster",str(path),str(base),str(base)+"_tmp",
                                "--threads","2","-s","7.5","--cluster-mode","0","--cov-mode","0",
                                "--min-seq-id",str(ident),"-c",str(cov)],stdout=log,stderr=log,check=True)
            c = clusters(Path(str(base)+"_cluster.tsv"))
            if set(c)!=set(owners.values()):
                raise ValueError("Incomplete deduplicated output")
            rows.append(allocate({i:c[p] for i,p in rep.items()},rec,held,name,level,False,out))
            rows[-1]["unique"] = len(owners)
        print(level,len(rows),flush=True)
    for r in rows:
        r.setdefault("unique","")
    save(out,rows,version=subprocess.check_output(["mmseqs","version"],text=True).strip(),seed=42)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","old","windows","out"):
        p.add_argument("--"+key,required=True,type=Path)
    args = p.parse_args()
    run(args.root,args.old,args.windows,args.out)
