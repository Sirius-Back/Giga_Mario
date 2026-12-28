"""Audit paired panels and replay allocation without editing historical splits."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import random

ROLES = ("train", "val", "test", "zsv")
METHODS = ("random", "gc", "kmer", "hashfrag", "mmseqs", "pangenome_k21")


def read_panel(path):
    records, families = {}, defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            i = r["id"]
            if not i or i in records or not r["pair_id"] or not r["sequence"]:
                raise ValueError(f"Bad or duplicate record: {i}")
            records[i] = r
            families[r["pair_id"]].append(i)
    for ids in families.values():
        if len(ids) != 2 or {records[i]["role"] for i in ids} != {"original", "mutant"}:
            raise ValueError(f"Not a complete pair: {ids}")
    return records, list(families.values())


def read_assignments(path):
    labels, groups = {}, {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="|"):
            i, label = row["ID"], row["train_test"]
            if i in labels or label not in ROLES or not row["fold"]:
                raise ValueError(f"Invalid assignment: {row}")
            labels[i], groups[i] = label, row["fold"]
    return labels, groups


def read_holdout(path, records):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="|"))
    if len(rows) != len(records) or {r["ID"] for r in rows} != records.keys():
        raise ValueError("Invalid holdout manifest")
    return {r["ID"] for r in rows if r["fold"] == "zsv"}


def validate(records, pairs, labels, held):
    if labels.keys() != records.keys() or set(labels.values()) != set(ROLES):
        raise ValueError("Missing or extra IDs, invalid or empty partition")
    if held != {i for i in labels if labels[i] == "zsv"}:
        raise ValueError("Holdout changed")
    if any((a in held) != (b in held) for a, b in pairs):
        raise ValueError("Incomplete holdout family")


def allocate(groups, targets, seed):
    """Shuffle intact groups, cut at cumulative targets. Overshoot is reported."""
    by_group = defaultdict(list)
    for i, g in groups.items():
        by_group[g].append(i)
    blocks = sorted(sorted(ids) for ids in by_group.values())
    if sum(targets.values()) != len(groups) or min(targets.values()) < 1:
        raise ValueError("Invalid allocation targets")
    random.Random(seed).shuffle(blocks)
    result, boundary = {}, 0
    for role, n in targets.items():
        boundary += n
        while len(result) < boundary:
            result.update(dict.fromkeys(blocks.pop(), role))
    if set(result.values()) != set(targets):
        raise ValueError("Empty partition after whole-group allocation")
    return result


def carve(labels, groups, seed):
    """Keep the original test and external IDs locked. Only repartition train+val."""
    pool = {i: groups[i] for i, r in labels.items() if r in ("train", "val")}
    locked = {groups[i] for i, r in labels.items() if r == "test"}
    if locked.intersection(pool.values()):
        raise ValueError("Test group crosses into development pool")
    counts = Counter(labels.values())
    return labels | allocate(pool, {r: counts[r] for r in ("val", "train")}, seed)


def audit(panel, labels, held):
    records, pairs = panel
    validate(records, pairs, labels, held)
    counts, exposed = Counter(labels.values()), Counter()
    for a, b in pairs:
        if labels[a] == "train":
            exposed[labels[b]] += 1
        if labels[b] == "train":
            exposed[labels[a]] += 1
    seq = {i: r["sequence"] for i, r in records.items() if r["role"] == "original"}
    dev = {s for i, s in seq.items() if i not in held}
    train = {records[i]["sequence"] for i in labels if labels[i] == "train"}
    external = [s for i, s in seq.items() if i in held]
    return {**{r: counts[r] for r in ROLES},
            "val_exposed": exposed["val"], "test_exposed": exposed["test"],
            "originals": len(seq), "unique_originals": len(set(seq.values())),
            "external_originals": len(external),
            "exact_in_dev_originals": sum(s in dev for s in external),
            "exact_in_train": sum(s in train for s in external)}


def synthetic(root, seeds, inputs):
    p, f = root / "records.jsonl", root / "fold.csv"
    panel = read_panel(p)
    held = read_holdout(f, panel[0])
    inputs.extend([p, f])
    for method in METHODS:
        path = root / "splits_hashfrag_ratios" / method / "split.csv"
        inputs.append(path)
        labels, groups = read_assignments(path)
        old = audit(panel, labels, held)
        yield dict(panel="paired", method=method, allocation="saved", seed=42, **old)
        if method == "hashfrag":
            source = root / "splits/hashfrag/hashfrag_work/hashFrag.homologous_groups.tsv"
            inputs.append(source)
            forward = {}
            with source.open() as handle:
                for token, g in csv.reader(handle, delimiter="\t"):
                    if not token.endswith("_Reversed"):
                        i = token.removeprefix("hf_")
                        if i in forward:
                            raise ValueError("Duplicate hashFrag ID")
                        forward[i] = g
            if forward != {i: groups[i] for i in groups if i not in held}:
                raise ValueError("Fold IDs disagree with hashFrag groups")
            for seed in seeds:
                new = carve(labels, groups, seed)
                yield dict(panel="paired", method=method, allocation="fixed_test",
                           seed=seed, **audit(panel, new, held))
        if method not in ("hashfrag", "mmseqs", "pangenome_k21", "random"):
            continue
        dev = {i: (i if method == "random" else g) for i, g in groups.items() if i not in held}
        for seed in seeds:
            new = allocate(dev, {"test": 4008, "val": 3599, "train": 32393}, seed)
            new.update(dict.fromkeys(held, "zsv"))
            yield dict(panel="paired", method=method, allocation="common",
                       seed=seed, **audit(panel, new, held))


def realistic(root, inputs):
    summary = root / "runs/summary.json"
    inputs.append(summary)
    for key, info in sorted(json.loads(summary.read_text()).items()):
        org, damage = key.rsplit("_", 1)
        p = root / "panels" / f"{org}_damage_{damage}.jsonl"
        dest = root / "runs" / key
        f = dest / "fold.csv"
        inputs.extend([p, f])
        panel = read_panel(p)
        held = read_holdout(f, panel[0])
        for method, status in info["status"].items():
            if status != "ok":
                yield dict(panel=key, method=method, allocation="failed", seed=42)
                continue
            path = dest / "splits" / method / "split.csv"
            inputs.append(path)
            labels, _ = read_assignments(path)
            if Counter(labels.values()) != info["splits"][method]["counts"]:
                raise ValueError(f"Counts differ from summary: {key}/{method}")
            yield dict(panel=key, method=method, allocation="saved", seed=42,
                       **audit(panel, labels, held))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--realistic", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = []
    rows = list(synthetic(args.paired, range(42, 52), inputs))
    if args.realistic:
        rows.extend(realistic(args.realistic, inputs))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "audit.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = {"python": platform.python_version(),
            "inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
