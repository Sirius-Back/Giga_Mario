"""Audit direct hashFrag edges and component growth even when allocation failed."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from intervention import verified
from windows import Components
from zsv import save


def edges(lines, n):
    hits = {}
    for q, s, score in lines:
        a, b = sorted(int(i.removesuffix("_Reversed").removeprefix("s")) for i in (q, s))
        if a < 0 or b >= n:
            raise ValueError("Unexpected hashFrag hit ID")
        if a != b:
            hits[a,b] = max(float(score), hits.get((a,b), -np.inf))
    return hits


def audit(hits, families, threshold):
    blocks = Components(range(len(families)))
    total = cross = 0
    for (a,b), score in hits.items():
        if score >= threshold:
            blocks.link(a,b)
            total += 1
            cross += int(families[a] != families[b])
    group = [blocks.find(i) for i in range(len(families))]
    return group, dict(edges=total, cross=cross, largest=max(Counter(group).values()),
                       groups=len(set(group)))


def run(source, coding, out):
    meta, panel = verified(source)
    model, rows = verified(coding)
    if meta["scores_sha256"] != model["source_sha256"]:
        raise ValueError("Source mismatch")
    lookup = {r["gene"]: r for r in panel}
    result = []
    for kind in ("ortholog", "paralog"):
        for j in range(5):
            folder = coding / f"{kind}_{j}"
            with np.load(folder / "truth.npz") as f:
                dev = [lookup[g] for g in f["gene"] if not int(lookup[g]["external"])]
            families = [r["family"] for r in dev]
            n = len(dev)
            for word, levels in ((5,(15,20)), (7,(25,45))):
                wd = folder / f"w{word}"
                fasta = "".join(f">s{i}\n{r['dna']}\n" for i,r in enumerate(dev))
                if (wd / "panel.fa").read_text() != fasta:
                    raise ValueError("Input order drift")
                with (wd / "hits.tsv").open() as f:
                    hits = edges(csv.reader(f, delimiter="\t"), n)
                for t in levels:
                    method = f"hf_w{word}_t{t}"
                    ids, stats = audit(hits, families, t)
                    with (wd / f"groups{t}.tsv").open() as f:
                        original = dict(csv.reader(f, delimiter="\t"))
                    mapping = {(k,original[f"s{i}"]) for i,k in enumerate(ids)}
                    ref = next(r for r in rows if r["method"] == method and
                               r["kind"] == kind and int(r["panel"]) == j)
                    if (len(mapping) != len(set(original.values())) or len(mapping) != stats["groups"]
                        or any(stats[k] != int(ref[k]) for k in ("groups","largest"))):
                        raise ValueError("Component mismatch")
                    result.append(dict(kind=kind, panel=j, method=method, n=n,
                                       status=ref["status"], **stats))
    out.mkdir(parents=True, exist_ok=False)
    save(out, result, coding=model["scores_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "coding", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
