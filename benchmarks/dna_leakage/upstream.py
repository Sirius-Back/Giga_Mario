"""Apply the official hashFrag allocator twice to the frozen 50k groups."""
import argparse
import csv
import hashlib
from importlib.metadata import version
from pathlib import Path
import subprocess

import numpy as np

from audit import audit, read_assignments, read_holdout, read_panel
from controls import macro_f1
from zsv import integrity, metrics, save


def assign(groups, directory):
    directory.mkdir()
    path = directory/"input.tsv"
    path.write_text("".join(f"{i}\t{g}\n" for i,g in groups.items()))
    subprocess.run(["hashFrag","create_orthogonal_splits_module","-i",str(path),
                    "--p-train","0.9","--p-test","0.1","-n","1","-s","42",
                    "-o",str(directory)],check=True)
    split, = directory.glob("*.split_001.tsv")
    with split.open() as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    roles = {a["id"]:a["split"] for a in rows}
    if set(roles)!=set(groups) or len(roles)!=len(rows) or set(roles.values())!={"train","test"}:
        raise ValueError("Unexpected upstream allocation")
    if len({(g,roles[i]) for i,g in groups.items()})!=len(set(groups.values())):
        raise ValueError("Crossing group")
    return roles


def run(root, out):
    import torch
    from replay_site import nearest
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    path = root/"splits/hashfrag/hashfrag_work/hashFrag.homologous_groups.tsv"
    entries = [line.split("\t") for line in path.read_text().splitlines()]
    tokens = dict(entries)
    if len(entries)!=len(tokens):
        raise ValueError("Duplicate group token")
    saved,groups = read_assignments(root/"splits_hashfrag_ratios/hashfrag/split.csv")
    held = read_holdout(root/"fold.csv",saved)
    forward = {i:g for i,g in tokens.items() if not i.endswith("_Reversed")}
    if forward!={"hf_"+i:g for i,g in groups.items() if i not in held}:
        raise ValueError("Archive groups differ")
    if any(forward.get(i.removesuffix("_Reversed"))!=g for i,g in tokens.items()):
        raise ValueError("Strand outside group")
    first = assign(tokens,out/"outer")
    second = assign({i:g for i,g in tokens.items() if first[i]=="train"},out/"inner")
    role = dict.fromkeys(held,"zsv")
    for i in forward:
        role[i[3:]] = "test" if first[i]=="test" else ("val" if second[i]=="test" else "train")
    records, pairs = read_panel(root/"records.jsonl")
    audit((records,pairs),role,held)
    dna = {i:r["sequence"] for i,r in records.items()}
    check = integrity(dna,{i:r["pair_id"] for i,r in records.items()},role)
    (out/"split.csv").write_text("ID|train_test|fold\n"+"".join(
        f"{i}|{role[i]}|{groups[i]}\n" for i in records))
    x = torch.tensor([["ACGT".index(c) for c in seq] for seq in dna.values()])
    x = torch.nn.functional.one_hot(x,4).flatten(1).float()
    by_id = {i:j for j,p in enumerate(pairs) for i in p}
    scores = {}
    for mode in ("legacy","labels"):
        seed = 42 if mode=="legacy" else np.random.SeedSequence([1392,42]).spawn(1)[0]
        masks = np.random.default_rng(seed).integers(0,2,(len(pairs),100))
        scores[mode] = (masks[[by_id[i] for i in records]],dict(train=1.))
    roles = np.asarray([role[i] for i in records])
    tr = torch.tensor(np.flatnonzero(roles=="train"))
    for name in ("val","test","zsv"):
        q = torch.tensor(np.flatnonzero(roles==name))
        idx = nearest(x,tr,q).numpy()
        np.save(out/f"{name}_neighbor.npy",idx)
        for y,s in scores.values():
            s[name] = macro_f1(y[q.numpy()],y[idx],2)
    rows = [dict(mode=mode,train_n=len(tr),**check,**metrics(**s),
                 test_symmetric_difference=sum((role[i]=="test")!=(saved[i]=="test") for i in role))
            for mode,(_,s) in scores.items()]
    save(out,rows,hashfrag=version("hashFrag"),seed=42,token_n=len(tokens),
         groups_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.paired,args.out)
