"""Fixed-length synthetic stress test. Only grouping varies, allocation is shared."""
import argparse
from collections import Counter
import csv
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import time

import numpy as np

from audit import allocate
from controls import macro_f1
from windows import Components
from zsv import integrity, metrics, save


def draw(seed, rate, size=1000):
    dna, edit, mask, ids = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
    x = dna.integers(0, 4, (size, 100))
    changes = edit.random(x.shape) < rate
    while (~changes.any(1)).any():
        zero = ~changes.any(1)
        changes[zero] = edit.random((zero.sum(),100)) < rate
    alt = (x + changes * edit.integers(1,4,x.shape)) % 4
    m = mask.integers(0,2,x.shape)
    order = ids.permutation(2*size)
    return np.vstack([x,alt])[order], np.vstack([m,m])[order], order % size


def graph_groups(matches, cutoff):
    groups = Components(range(len(matches)))
    for i,j in zip(*np.where(np.triu(matches >= cutoff, k=1))):
        groups.link(int(i), int(j))
    return {i:groups.find(i) for i in range(len(matches))}


def hashfrag(d, seq, word, thresholds=(25,45,60)):
    from hashFrag.modules import process_blast_results_module, identify_homologous_groups_module
    d.mkdir()
    with (d/"panel.fa").open("w") as f:
        for i,s in enumerate(seq):
            f.write(f">s{i}\n{s}\n")
    with (d/"blast.log").open("w") as log:
        subprocess.run(["hashFrag","blastn_module","-f","panel.fa","-w",str(word),"-T","2",
                        "-o",".","--blastdb-label","hashFrag"], cwd=d, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    hits = str(d/"hits.tsv")
    process_blast_results_module.run(SimpleNamespace(blastn_path=str(d/"hashFrag.blastn.out"),
        processed_blastn_path=hits,reward=1,penalty=-1,gapopen=2,gapextend=1))
    for t in thresholds:
        dest = d/f"groups{t}.tsv"
        identify_homologous_groups_module.run(SimpleNamespace(
            hits_path=hits, threshold=t, output_path=str(dest)))
        groups = {}
        for line in dest.read_text().splitlines():
            token,g = line.split("\t")
            if not token.endswith("_Reversed"):
                key = int(token[1:])
                if key in groups:
                    raise ValueError("Duplicate hashFrag ID")
                groups[key] = g
        if set(groups) != set(range(len(seq))):
            raise ValueError(f"Missing IDs: {len(seq)-len(groups)}")
        yield f"hf_w{word}_t{t}", groups


def groups_for(d, seq):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from src.splits.pangenome import build_hash_majority_clusters
    yield "random", dict(enumerate(range(len(seq))))
    for word in (11,7):
        yield from hashfrag(d/f"w{word}",seq,word)
    for k in (15,21):
        native = build_hash_majority_clusters(seq,k=k,collect_edges=False)
        yield f"pangenome_{k}", dict(enumerate(map(int,native.cluster_ids)))


def evaluate(d, seed, rate):
    d.mkdir()
    x, y, family = draw(seed, rate)
    text = ["".join("ACGT"[c] for c in r) for r in x]
    dev = np.flatnonzero(family < 800)
    seq = [text[i] for i in dev]
    np.savez_compressed(d/"panel.npz", x=x, y=y, family=family)
    features = np.eye(4,dtype=np.float32)[x].reshape(len(x),-1)
    scores = features @ features.T
    rev = np.eye(4,dtype=np.float32)[3-x[dev,::-1]].reshape(len(dev),-1)
    identity = np.maximum(scores[np.ix_(dev,dev)], features[dev] @ rev.T)
    candidates = list(groups_for(d,seq))
    candidates += [(f"aligned_{i}",graph_groups(identity,i)) for i in (50,60,70)]
    candidates.append(("oracle",dict(enumerate(family[dev]))))
    for name, groups in candidates:
        info = dict(seed=seed, rate=rate, method=name, groups=len(set(groups.values())),
                    largest=max(Counter(groups.values()).values()))
        targets = {"test":160,"val":160,"train":1280}
        try:
            a = allocate(groups,targets,seed)
            if max(abs(Counter(a.values())[r]-n) for r,n in targets.items())>16:
                raise ValueError("Size mismatch")
        except ValueError:
            (d/f"{name}.failed").write_text("Infeasible whole-group quota\n")
            yield info | dict(status="infeasible")
            continue
        roles = {i:"zsv" for i in range(len(x))}
        roles.update({int(dev[i]):r for i,r in a.items()})
        check = integrity(dict(enumerate(text)),dict(enumerate(family)),roles)
        idx = {r:np.flatnonzero(np.array(list(roles.values()))==r) for r in ("train","val","test","zsv")}
        tr = idx["train"]
        preds = tr[scores[:,tr].argmax(1)]
        with (d/f"{name}.tsv").open("w") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["index","group","role","neighbor"])
            by_id = {int(dev[i]):v for i,v in groups.items()}
            writer.writerows((i,by_id.get(i,"zsv"),r,preds[i]) for i,r in roles.items())
        result = metrics(**{role:macro_f1(y[q],y[preds[q]],2) for role,q in idx.items()})
        yield info | dict(status="ok", **check, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[401,402,403,404,405])
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    start = time.monotonic()
    for seed in args.seeds:
        for rate in (.10,.25,.40):
            rows.extend(evaluate(args.out/f"{seed}_{rate}",seed,rate))
            print(seed,rate,len(rows),round(time.monotonic()-start,1),flush=True)
    save(args.out,rows,hashfrag=version("hashFrag"),blast=subprocess.check_output(
        ["blastn","-version"],text=True).splitlines()[0],seeds=args.seeds)


if __name__ == "__main__":
    main()
