"""Decompose binary split effects on identical queries in the previously scored S107 ledger."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from draw_support import KEY, SLOTS, index

ROLES = ("val", "test", "zsv")
TOL = 1e-10


def decompose(h, f):
    for k in ("n", "groups", "role", "part", *KEY, "mode"):
        if h[k] != f[k]:
            raise ValueError(f"Different evaluation units for {k}")
    if h["endpoint"] != "binary" or (h["method"], f["method"]) != ("hf_w7_t25", "family"):
        raise ValueError("Expected ordered binary pair")
    # Same binary targets imply identical target variance, which cancels.
    bias = float(h["constant"]) - float(f["constant"])
    covariance = float(f["pairing_gain"]) - float(h["pairing_gain"])
    variance = float(h["spread_cost"]) - float(f["spread_cost"])
    net = covariance + variance
    gain = float(h["observed"]) - float(f["observed"])
    if not (abs(net - float(f["net"]) + float(h["net"])) < TOL and abs(bias + net - gain) < TOL):
        raise ValueError("Inconsistent Brier components")
    return dict(gain=gain, bias=bias, covariance=covariance, variance=variance, net=net)


def read_forecasts(root, slot):
    folder = root / "data" / f"pairing1664_{slot}"
    meta = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    path = folder / "scores.tsv"
    if (meta["slots"] != [int(slot)] or meta["commit"] != "53f18d67eff84c00f1ae905c1cd7e3c6dd493230" or
            hashlib.sha256(path.read_bytes()).hexdigest() != meta["scores_sha256"]):
        raise ValueError("Inconsistent slot receipt")
    records = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if r["endpoint"] != "binary" or r["part"] != "all":
                continue
            key = tuple(r[k] for k in (*KEY, "mode", "role", "method"))
            if key in records or r["slot"] != slot:
                raise ValueError("Unexpected binary record")
            records[key] = r
    if len(records) != 768:
        raise ValueError("Incomplete binary forecasts")
    return records


def audit(root):
    pairs = index(root, "pairing_filters20.tsv", (*KEY, "mode"))
    draws = index(root, "data/paired_summary/draws.tsv", (*KEY, "mode"))
    for slot in SLOTS:
        records = read_forecasts(root, slot)
        for key, pair in sorted(pairs.items()):
            if pair["slot"] != slot or pair["endpoint"] != "binary":
                continue
            d = {k: pair[k] for k in (*KEY, "mode", "with_net", "all_three")}
            draw = draws[key]
            for role in ROLES:
                h, f = (records[key+(role, method)] for method in ("hf_w7_t25", "family"))
                parts = decompose(h, f)
                for a, record in (("hf", h), ("family", f)):
                    if not abs(float(draw[a+"_"+role]) - float(record["observed"])) < TOL:
                        raise ValueError("Changed original prediction")
                    d[role+"_"+a+"_net"] = float(record["net"])
                d[role+"_auc_gain"] = float(draw["family_"+role+"_auc"]) - float(draw["hf_"+role+"_auc"])
                for label, value in parts.items():
                    d[role+"_"+label] = value
            for role, name in (("val", "gap"), ("test", "test_gap")):
                for field in ("gain", "bias", "net"):
                    d[name+"_"+field] = d["zsv_"+field] - d[role+"_"+field]
                if not abs(d[name+"_gain"] - float(pair[name])) < TOL:
                    raise ValueError("Inconsistent signed gap")
            yield d


def generate(root, out):
    rows = list(audit(root))
    if len(rows) != 2560:
        raise ValueError("Unexpected number of binary comparisons")
    with (out/"brier1669.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    generate(args.archive, args.out)
