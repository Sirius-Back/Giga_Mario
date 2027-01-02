"""Regroup archived annotated windows. No sequence or label regeneration."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
from pathlib import Path
import random

import numpy as np

from audit import allocate, read_panel
from controls import macro_f1
from zsv import integrity, metrics, save

RC = str.maketrans("ACGT", "TGCA")
LEVELS = ("0.02", "0.05", "0.10", "0.20", "0.40")


def coordinates(raw, org):
    human = org == "human_chr22"
    ref = raw / ("chr22.fa.gz" if human else "ecoli.fna.gz")
    with gzip.open(ref, "rt") as f:
        genome = "".join(s.strip().upper() for s in f if not s.startswith(">"))
    anno = raw / ("hg38.ncbiRefSeq.gtf.gz" if human else "ecoli.gff.gz")
    with gzip.open(anno, "rt") as f:
        for line in f:
            a = line.rstrip().split("\t")
            if human:
                if len(a) < 13 or a[2] != "chr22" or not a[1].startswith("NM_"):
                    continue
                key, gene, strand = "chr22_"+a[1], a[12], a[3]
                center = int(a[6] if strand == "+" else a[7])
            else:
                if len(a) < 9 or a[2] != "CDS":
                    continue
                tags = dict(item.split("=", 1) for item in a[8].split(";") if "=" in item)
                name = next((v for k, v in tags.items() if k in {"Name", "locus_tag"}), "cds")
                strand = a[6]
                key, gene = f"ecoli_{name}_{a[3]}_{strand}", tags.get("locus_tag", name)
                center = int(a[3])-1 if strand == "+" else int(a[4])
            left = center-128
            s = genome[left:left+256]
            yield key, gene, left, s if strand == "+" else s.translate(RC)[::-1]


class Components:
    def __init__(self, names):
        self.parent = {k:k for k in names}

    def find(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def link(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def components(paths, raw, org, *, parents_only=False):
    records, _ = read_panel(paths[0])
    original = {r["pair_id"]:r["sequence"] for r in records.values() if r["role"] == "original"}
    uf = Components(original)
    positions, loci = {}, {}
    for key, gene, left, sequence in coordinates(raw, org):
        if key in original and sequence == original[key]:
            positions.setdefault(key, left)
            uf.link(key, loci.setdefault(gene, key))
    if positions.keys() != original.keys():
        raise ValueError(f"Unmapped windows: {list(original.keys()-positions.keys())[:5]}")
    ids = sorted(positions, key=positions.get)
    for a, b in zip(ids, ids[1:]):
        if positions[b] < positions[a]+256:
            uf.link(a, b)
    # Use one map across damage levels. Exact shared 41-mers are conservative links.
    owners = {}
    family = {i:r["pair_id"] for i, r in records.items()}
    for path in paths:
        data, _ = read_panel(path)
        if {i:r["pair_id"] for i,r in data.items()} != family:
            raise ValueError("Panel identity drift")
        for r in data.values():
            k, s = r["pair_id"], r["sequence"]
            if len(s) != 256 or len(r["sites"]) != 256:
                raise ValueError("Length mismatch")
            if parents_only and r["role"] != "original":
                continue
            if r["role"] == "original":
                if original[k] != s:
                    raise ValueError("Original changed")
                if path != paths[0]:
                    continue
            rev = s.translate(RC)[::-1]
            for j in range(216):
                key = min(s[j:j+41], rev[215-j:256-j])
                other = owners.setdefault(key, k)
                if other != k:
                    uf.link(k, other)
    return {i:uf.find(f) for i,f in family.items()}


def split_pair(groups, seed):
    n = len(groups)
    n_z = round(.2*n)
    n_val = round(.072*n)
    n_test = round(.08*n)
    targets = {"zsv":n_z, "test":n_test, "val":n_val, "train":n-n_z-n_val-n_test}
    # Minimize allocation error over fixed seeds using sizes only.
    valid = []
    for j in range(64):
        try:
            a = allocate(groups, targets, seed+j)
        except ValueError:
            continue
        count = Counter(a.values())
        error = max(abs(count[r]-t) for r,t in targets.items())
        if error <= n*.01:
            valid.append((error,j,a))
    if not valid:
        raise ValueError("Infeasible whole-group sizes")
    _, j, grouped = min(valid)
    pool = sorted(i for i,v in grouped.items() if v != "zsv")
    order = pool.copy()
    random.Random(seed).shuffle(order)
    baseline = grouped | {i:grouped[k] for i,k in zip(pool,order)}
    return {"random":baseline, "component":grouped}, seed+j


def quarantine(groups, audited, frozen, seed):
    from quota import allocate_checked
    external = {audited[i] for i in frozen}
    drop = {i for i in groups if i not in frozen and audited[i] in external}
    kept = {i:g for i,g in audited.items() if i not in drop}
    dev = {i:g for i,g in kept.items() if i not in frozen}
    roles, info = allocate_checked(dev,seed,(.81,.10,.09))
    if not roles:
        raise ValueError(f"Infeasible after quarantine: {info}")
    ids = sorted(dev)
    shuffled = ids.copy()
    random.Random(seed).shuffle(shuffled)
    z = dict.fromkeys(frozen,"zsv")
    return kept, {"random":z | {i:roles[j] for i,j in zip(ids,shuffled)},
                  "component":z | roles}, drop


def run_models(records, split, dest, *, weighted=False):
    import torch
    from torch import nn
    from replay_site import nearest
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    ids = list(records)
    idx = {r:torch.tensor([j for j,i in enumerate(ids) if split[i]==r])
           for r in ("train", "val", "test", "zsv")}
    x = torch.tensor([["ACGT".index(c) for c in records[i]["sequence"]] for i in ids])
    x = nn.functional.one_hot(x, 4).flatten(1).float()
    y = torch.tensor([records[i]["sites"] for i in ids]).long()
    if any(len(torch.unique(y[t])) != 2 for t in idx.values()):
        raise ValueError("Missing class")
    tr = idx["train"]
    weight = None
    if weighted:
        counts = torch.bincount(y[tr].flatten())
        weight = torch.tensor([1., counts[0]/counts[1]])
    else:
        nn_scores = {}
        for role, q in idx.items():
            matches = nearest(x, tr, q) if role != "train" else tr
            nn_scores[role] = macro_f1(y[q].numpy(), y[matches].numpy(), 2)
            np.save(dest/f"neighbor_{role}.npy", matches.numpy())
        yield "1nn", metrics(**nn_scores)
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 512),
                          nn.Unflatten(1, (256, 2)))
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(42)
    trace = []
    for epoch in range(1, 7):
        model.train()
        for b in tr[rng.permutation(len(tr))].split(64):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[b]).flatten(0, 1), y[b].flatten(), weight=weight)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            scores = {}
            for role, q in idx.items():
                pred = torch.cat([model(x[b]).argmax(-1) for b in q.split(256)]).numpy()
                scores[role] = macro_f1(y[q].numpy(), pred, 2)
                if epoch == 6:
                    np.savez_compressed(dest/f"{role}.npz", index=q.numpy(), y=y[q].numpy(), pred=pred)
        trace.append(dict(epoch=epoch, **metrics(**scores)))
    with (dest/"epochs.tsv").open("w") as f:
        writer = csv.DictWriter(f, list(trace[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(trace)
    torch.save(model.state_dict(), dest/"model.pt")
    yield "mlp", metrics(**scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-first",action="store_true")
    parser.add_argument("--quarantine",action="store_true")
    args = parser.parse_args()
    if args.quarantine and not args.source_first:
        parser.error("--quarantine requires --source-first")
    args.out.mkdir(parents=True, exist_ok=False)
    rows, digests = [], {}
    for org in ("human_chr22", "ecoli"):
        paths = [args.root/"panels"/f"{org}_damage_{level}.jsonl" for level in LEVELS]
        groups = components(paths[:1], args.root/"raw", org, parents_only=True) if args.source_first else components(paths, args.root/"raw", org)
        arms, seed = split_pair(groups, 4200)
        dropped = set()
        if args.source_first:
            # No derived bases or scores influence membership. Use descendants only to veto.
            frozen = {i:r for i,r in arms["component"].items() if r=="zsv"}
            audited = components(paths,args.root/"raw",org)
            if set(groups)!=set(audited):
                raise ValueError("ID drift")
            if {audited[i] for i in frozen} & {g for i,g in audited.items() if i not in frozen}:
                if not args.quarantine:
                    raise ValueError("Post-augmentation link crosses frozen ZSV")
                groups,arms,dropped = quarantine(groups,audited,frozen,seed)
            (args.out/f"{org}_excluded.txt").write_text("".join(i+"\n" for i in sorted(dropped)))
            (args.out/f"{org}_zsv.txt").write_text("".join(i+"\n" for i in sorted(frozen)))
        print(org, len(set(groups.values())), Counter(arms["component"].values()), flush=True)
        for level, path in zip(LEVELS, paths):
            digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            records, _ = read_panel(path)
            records = {i:r for i,r in records.items() if i not in dropped}
            seq = {i:r["sequence"] for i,r in records.items()}
            family = {i:r["pair_id"] for i,r in records.items()}
            for arm, labels in arms.items():
                stats = integrity(seq, family, labels)
                group_check = integrity(seq, groups, labels)
                if arm == "component" and (group_check["val_kin"] or group_check["test_kin"]):
                    raise ValueError("Split component")
                dest = args.out / f"{org}_{level}_{arm}"
                dest.mkdir()
                with (dest/"split.csv").open("w") as f:
                    f.write("ID|train_test|fold\n")
                    for i in records:
                        f.write(f"{i}|{labels[i]}|{groups[i]}\n")
                for name, result in run_models(records, labels, dest):
                    rows.append(dict(panel=org, level=level, split=arm, model=name,
                                     excluded=len(dropped), grouping_seed=seed, groups=len(set(groups.values())),
                                     train_n=sum(v=="train" for v in labels.values()), **stats,
                                     val_group=group_check["val_kin"], test_group=group_check["test_kin"],
                                     **result))
                print(dest.name, result, flush=True)
    import torch
    save(args.out, rows, source_first=args.source_first, quarantine=args.quarantine, sha256=digests, torch=torch.__version__, train_seed=42)


if __name__ == "__main__":
    main()
