"""Shared zero-shot checks and score direction. Never select checkpoints here."""
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess

import numpy as np


def metrics(train, val, test, zsv, *, loss=False):
    if not all(map(math.isfinite, (train, val, test, zsv))):
        raise ValueError("Missing or non-finite score")
    sign = -1 if loss else 1
    return dict(train=train, val=val, test=test, zsv=zsv,
                gap=sign*(val-zsv), test_gap=sign*(test-zsv))


def canonical(s):
    if not s or set(s) - set("ACGT"):
        raise ValueError("Invalid DNA")
    return min(s, s.translate(str.maketrans("ACGT", "TGCA"))[::-1])


def integrity(seqs, family, split, *, require_clean=True):
    """Count records in each evaluation role, never deduplicate the denominator."""
    if not (seqs.keys() == family.keys() == split.keys()):
        raise ValueError("ID mismatch")
    if set(split.values()) != {"train", "val", "test", "zsv"}:
        raise ValueError("Missing or unexpected role")
    if any(f is None or f == "" for f in family.values()):
        raise ValueError("Missing ancestry")
    c = {i: canonical(s) for i, s in seqs.items()}
    out = {}
    for role in ("val", "test", "zsv"):
        ref = [i for i, r in split.items() if (r != "zsv" if role == "zsv" else r == "train")]
        query = [i for i, r in split.items() if r == role]
        families, strings = {family[i] for i in ref}, {c[i] for i in ref}
        out[role+"_n"] = len(query)
        out[role+"_kin"] = sum(family[i] in families for i in query)
        out[role+"_exact_rc"] = sum(c[i] in strings for i in query)
    if require_clean and (out["zsv_kin"] or out["zsv_exact_rc"]):
        raise ValueError(f"Contaminated ZSV: {out}")
    return out


def save(out, rows, **meta):
    out = Path(out)
    with (out / "scores.tsv").open("x", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    here = Path(__file__).resolve().parent
    meta.update(python=platform.python_version(), numpy=np.__version__,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, text=True).strip(),
                scores_sha256=hashlib.sha256((out/"scores.tsv").read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n")


def legacy(root, paired, out):
    from audit import read_panel, read_assignments
    from train_probe import make_panel, partition
    rows = []
    data = root/"neural_v2"
    for r in csv.DictReader((data/"metrics.tsv").open(), delimiter="\t"):
        seqs, families, roles = {}, {}, {}
        panel = make_panel(int(r["seed"]))
        for role, (x, _, ids) in partition(panel, r["exposure"] == "present").items():
            for bases, i in zip(x.argmax(-1).numpy(), ids):
                key = (role, int(i))
                seqs[key] = "".join("ACGT"[b] for b in bases)
                roles[key] = "zsv" if role == "external" else role
                families[key] = int(i)
        scores = metrics(*(float(r[k]) for k in ("train", "val", "test", "external")))
        rows.append(dict(panel="probe", seed=r["seed"], split=r["exposure"], model=r["arch"],
                         objective=r["objective"], head=r["head"], **scores,
                         **integrity(seqs, families, roles)))
    rec, _ = read_panel(paired/"records.jsonl")
    for mode in ("saved", "fixed_test"):
        d = root/"retrain"/mode
        roles, _ = read_assignments(d/"split.csv")
        check = integrity({i:r["sequence"] for i,r in rec.items()},
                          {i:r["pair_id"] for i,r in rec.items()}, roles)
        last = json.loads((d/"metrics.json").read_text())["epochs"][-1]
        rows.append(dict(panel="50k", seed=42, split=mode, model="mlp", objective="mask",
                         head="mask", **metrics(*(last[k] for k in ("train","val","test","zsv"))),
                         **check))
    out.mkdir(parents=True, exist_ok=False)
    save(out, rows, source=str(root))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for arg in ("root", "paired", "out"):
        parser.add_argument("--"+arg, required=True, type=Path)
    legacy(**vars(parser.parse_args()))
