"""Conditional sensitivity to assignment. Seeds do not create independent panels."""
import argparse
from pathlib import Path

import numpy as np

from coding import kernel
from coding_qc import check
from intervention import evaluate, verified
from quota import allocate_checked
from zsv import integrity, save


def canonical(labels):
    first = {}
    return {i: first.setdefault(label, i) for i,label in enumerate(labels)}


def run(source, coding, out):
    meta, panel = verified(source)
    model, rows = verified(coding)
    if meta["scores_sha256"] != model["source_sha256"]:
        raise ValueError("Source mismatch")
    lookup = {r["gene"]: r for r in panel}
    result = []
    for kind in ("ortholog","paralog"):
        for j in range(5):
            folder = coding / f"{kind}_{j}"
            with np.load(folder / "truth.npz") as f:
                rec = [lookup[g] for g in f["gene"]]
                gc, y, distal = f["visible"], f["code"], f["gc3"]
            dna = {i:r["dna"] for i,r in enumerate(rec)}
            fam = {i:r["family"] for i,r in enumerate(rec)}
            dev = [i for i,r in enumerate(rec) if not int(r["external"])]
            gram = kernel([r["aa"] for r in rec])
            methods = sorted({r["method"] for r in rows if r["kind"] == kind and
                              int(r["panel"]) == j and r["status"] == "ok"})
            for method in methods:
                with np.load(folder / f"{method}.npz") as f:
                    np.testing.assert_array_equal(dev, f["dev"])
                    groups = canonical(f["group"])
                for seed in range(144100,144120):
                    assigned, info = allocate_checked(groups, seed)
                    if not assigned:
                        raise ValueError(f"Unstable quota {kind} {j} {method} {seed}")
                    roles = np.full(len(rec), "zsv", dtype="U5")
                    roles[dev] = [assigned[i] for i in range(len(dev))]
                    tr = np.flatnonzero(roles == "train")
                    record = dict(kind=kind, panel=j, method=method, seed=seed, train_n=len(tr),
                                  **integrity(dna, fam, dict(enumerate(roles))))
                    for name, pred, scores in evaluate(gram,gc,y,distal,roles,tr):
                        if name == "aa_ridge":
                            record.update(check(y,pred,distal,roles))
                            record.update(scores)
                        if name == "gc3_ols":
                            record.update(gc_z=scores["zsv"], gc_g=scores["gap"])
                    result.append(record)
            print(kind, j, len(result), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    save(out, result, coding=model["scores_sha256"], repeats=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","coding","out"):
        p.add_argument("--"+name, type=Path, required=True)
    run(**vars(p.parse_args()))
