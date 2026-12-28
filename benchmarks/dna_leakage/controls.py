"""Fixed-query sensitivity controls. No homology algorithm is used here."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np


def macro_f1(y, pred, k):
    matrix = np.bincount((k * y + pred).ravel(), minlength=k*k).reshape(k, k)
    return float((2 * matrix.diagonal() / np.maximum(1, matrix.sum(0)+matrix.sum(1))).mean())


def lookup(x, y, query, k):
    """Learn a shared substitution table by counts, with ties going to the lowest code."""
    table = np.bincount((x * k + y).ravel(), minlength=4*k).reshape(4, k)
    return table.argmax(axis=1)[query]


def design(x):
    return np.column_stack((np.ones(len(x)), ((x == 1) | (x == 2)).sum(1)))


def run(seed, n=256, length=64):
    # Four independent random streams: sequences, mutations, site masks, family effects.
    dna, edit, site, effect = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
    parent = dna.integers(0, 4, (3*n, length))
    query = parent[:n].copy()
    change = edit.random(query.shape) < 0.1
    query[change] = (query[change] + edit.integers(1, 4, change.sum())) % 4
    masks = site.integers(0, 2, parent.shape)
    intercept = effect.normal(size=len(parent))

    def targets(x, ids):
        gc_z = (design(x)[:, 1] - length/2) / np.sqrt(length/4)
        return {"seq2seq_rc": 3 - x[:, ::-1], "seq2site_A": (x == 0).astype(int),
                "seq2site_family": masks[ids], "seq2expression_gc": gc_z,
                "seq2expression_mixed": (gc_z + intercept[ids]) / np.sqrt(2),
                "seq2expression_family": intercept[ids]}

    truth = targets(query, np.arange(n))
    # Keep background and queries fixed. Exchange unrelated parents for true parents.
    for arm, offset in (("absent", n), ("present", 0)):
        ids = np.r_[2*n:3*n, offset:offset+n]
        x = parent[ids]
        y = targets(x, ids)
        nn = np.array([np.count_nonzero(x != q, axis=1).argmin() for q in query])
        for task, target in truth.items():
            predictions = {"1nn": y[task][nn]}
            if target.ndim == 1:
                coef = np.linalg.lstsq(design(x), y[task], rcond=None)[0]
                predictions["gc_ols"] = design(query) @ coef
            else:
                rc = task == "seq2seq_rc"
                k = 4 if rc else 2
                predictions["reversed_lookup" if rc else "lookup"] = lookup(
                    x[:, ::-1] if rc else x, y[task], query[:, ::-1] if rc else query, k)
            for model, pred in predictions.items():
                if target.ndim == 1:
                    metric, score = "mse", float(np.mean((target-pred)**2))
                else:
                    metric, score = "macro_f1", macro_f1(target, pred, k)
                yield dict(seed=seed, n_query=n, n_train=len(ids), length=length, arm=arm,
                           task=task, model=model, metric=metric, score=round(score, 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for seed in range(101, 111) for r in run(seed)]
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "scores.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info = {"python": platform.python_version(), "numpy": np.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
