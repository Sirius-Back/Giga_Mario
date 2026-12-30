"""Audit repeated filter comparisons and matched single/shared quartets on the S107 ledger."""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np


BLOCK = ("source", "assay", "arch", "endpoint", "stage")
KEY = (*BLOCK, "slot", "tissue")
SLOTS = tuple(map(str, range(20, 40)))
TISSUES = ("kidney", "liver", "lung", "stomach")
EFFECTS = ("zsv", "gap", "test_gap", "absolute_gap", "absolute_test_gap")
PRIMARY = ("zsv", "absolute_gap", "absolute_test_gap")
FILES = {
    "pairing_filters20.tsv": "e5d44fc05ce81de4ae4b12b25b01dd678d5cf10227ac9b74eed3bc23c7b54817",
    "data/gate1635/arms.tsv": "3b386521a5bade5b00caf802e130419cd6c167b2cdb989981588a7c4061859ca",
    "data/paired_summary/draws.tsv": "f34531c7e4ffe97bbc8925c019f23e833f52421b1e415c8829a630b48845fc97",
}


def index(root, name, fields):
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Changed input {path.name}")
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["stage"] not in ("selected", "last") or row["tissue"] == "macro" or row.get("stratum", "all") != "all":
                continue
            key = tuple(row[k] for k in fields)
            if key in result:
                raise ValueError(f"Repeated key {key}")
            result[key] = row
    return result


def compare(pair, draw, hf, family):
    # Eligibility does not depend on external errors or improvement direction.
    fits = all(int(a[k]) for a in (hf, family) for k in ("train", "source_val", "val", "test"))
    skills = [float(a["skill"]) for a in (hf, family)]
    matched = fits and abs(skills[0] - skills[1]) <= 0.05
    eligible = bool(int(pair["with_net"]))
    if matched != bool(int(pair["match"])) or (eligible and not matched):
        raise ValueError("Invalid source match")
    d = {k: pair[k] for k in (*KEY, "mode")}
    d.update(eligible=int(eligible), hf_skill=skills[0], family_skill=skills[1])
    for arm in ("hf", "family"):
        for k in ("zsv", "val", "test", "gap", "test_gap"):
            d[arm+"_"+k] = float(draw[arm+"_"+k])
        for role, gap in (("val", "gap"), ("test", "test_gap")):
            if not np.isclose(d[arm+"_zsv"]-d[arm+"_"+role], d[arm+"_"+gap], rtol=0, atol=1e-10):
                raise ValueError("Reversed or inconsistent gap")
    for k in (*EFFECTS, "val", "test"):
        if k.startswith("absolute_"):
            g = k.removeprefix("absolute_")
            delta = abs(d["hf_"+g]) - abs(d["family_"+g])
        else:
            delta = d["hf_"+k] - d["family_"+k]
        if k in EFFECTS and not abs(delta - float(pair[k])) < 1e-10:
            raise ValueError(f"Changed delta {k}")
        d[k] = delta
    d["win"] = int(all(d[k] > 0 for k in PRIMARY))
    if d["win"] != int(pair["all_three"]):
        raise ValueError("Inconsistent joint win")
    d["both_negative"] = int(max(d["hf_gap"], d["hf_test_gap"]) < 0)
    d["both_positive"] = int(min(d["hf_gap"], d["hf_test_gap"]) > 0)
    d["reversal"] = int(any(d["hf_"+g]*d["family_"+g] < 0 for g in ("gap", "test_gap")))
    d["ordinary_preserved"] = int(min(d["val"], d["test"]) >= 0)
    return d


def quartet(single, shared):
    d = {k: single[k] for k in KEY}
    if any(d[k] != shared[k] for k in KEY) or single["mode"] != d["assay"] or shared["mode"] != "shared":
        raise ValueError("Mismatched or duplicated modes")
    d["filters"] = int(single["eligible"] and shared["eligible"])
    d["mode_distance"] = max(abs(single[a+"_skill"] - shared[a+"_skill"]) for a in ("hf", "family"))
    d["eligible"] = int(d["filters"] and d["mode_distance"] <= 0.05)
    for k in EFFECTS:
        d["change_"+k] = shared[k] - single[k]
        d["reduction_"+k] = abs(single[k]) - abs(shared[k])
    d["stable"] = int(all(d["reduction_"+k] > 0 for k in PRIMARY))
    for arm in ("hf", "family"):
        d[arm+"_gain"] = single[arm+"_zsv"] - shared[arm+"_zsv"]
    d["preserved"] = int(min(d["hf_gain"], d["family_gain"]) >= 0)
    return d


def ratio(a, b):
    return float(a / b) if b else None


def limits(values):
    values = [v for v in values if v is not None]
    return (len(values), min(values), max(values)) if values else (0, None, None)


def support(rows, weights):
    """Conditional win frequency. Keep zero-yield slots in every sampling frame."""
    counts = np.array([[sum(r["win"] for r in rows if r["slot"] == s),
                        sum(r["slot"] == s for r in rows)] for s in SLOTS], dtype=np.int64)
    wins, n = counts.sum(axis=0)
    if n != len(rows):
        raise ValueError("Unknown slot")
    result = dict(n=int(n), wins=int(wins), rate=ratio(wins, n),
                  eligible_slots=int((counts[:, 1] > 0).sum()), winning_slots=int((counts[:, 0] > 0).sum()),
                  eligible_tissues=len({r["tissue"] for r in rows}),
                  winning_tissues=len({r["tissue"] for r in rows if r["win"]}))
    for field, groups in (("slot", SLOTS), ("tissue", TISSUES)):
        rates = []
        for g in groups:
            kept = [r for r in rows if r[field] != g]
            rates.append(ratio(sum(r["win"] for r in kept), len(kept)))
        result[field+"_defined"], result[field+"_min"], result[field+"_max"] = limits(rates)
    w, den = (weights @ counts).T
    valid = den > 0
    result["boot_valid"] = int(valid.sum())
    result["low"], result["high"] = np.quantile(w[valid]/den[valid], [.025, .975]) if valid.any() else (None, None)
    return result


def audit(root):
    pairs, arms, draws = [index(root, name, (*KEY, "mode", "method") if name.endswith("arms.tsv")
                                else (*KEY, "mode")) for name in FILES]
    if len(pairs) != 7680 or len(arms) != 15360 or set(pairs) != set(draws):
        raise ValueError("Incomplete panel")
    comparisons, groups = [], defaultdict(dict)
    for key, row in sorted(pairs.items()):
        h, f = (arms[key+(m,)] for m in ("hf_w7_t25", "family"))
        result = compare(row, draws[key], h, f)
        comparisons.append(result)
        groups[key[:-1]][key[-1]] = result
    quartets = [quartet(group[k[1]], group["shared"]) for k, group in groups.items()]
    if len(quartets) != 3840:
        raise ValueError("Incomplete quartets")
    weights = np.random.default_rng(1668).multinomial(20, [1/20]*20, size=10000)
    summary = []
    for key in sorted({k[:len(BLOCK)] for k in groups}):
        a = dict(zip(BLOCK, key))
        def subset(items):
            return [r for r in items if all(r[k] == v for k, v in a.items())]
        panel, quads = subset(comparisons), subset(quartets)
        if len(panel) != 160 or len(quads) != 80:
            raise ValueError("Missing comparisons")
        qualified = [q for q in quads if q["eligible"]]
        for mode in ("pooled", a["assay"], "shared"):
            sample = [r for r in panel if mode == "pooled" or mode == r["mode"]]
            eligible = [r for r in sample if r["eligible"]]
            winners = [r for r in eligible if r["win"]]
            d = dict(a, mode=mode, raw_n=len(sample), raw_wins=sum(r["win"] for r in sample),
                     **support(eligible, weights))
            for field in ("both_negative", "both_positive", "reversal", "ordinary_preserved"):
                d[field] = sum(r[field] for r in winners)
            for k in (*EFFECTS, "val", "test"):
                d["median_"+k] = np.median([r[k] for r in eligible]) if eligible else None
            # Report each quartet once, never once for each constituent mode.
            d.update(q_filters=sum(q["filters"] for q in quads), q_match=len(qualified),
                     q_slots=len({q["slot"] for q in qualified}), q_stable=sum(q["stable"] for q in qualified),
                     q_preserved=sum(q["stable"] and q["preserved"] for q in qualified))
            if mode != "pooled":
                for field in list(d):
                    if field.startswith("q_"):
                        d[field] = None
            summary.append(d)
    return comparisons, quartets, summary


def generate(root, out):
    for name, items in zip(("comparisons", "quartets", "support"), audit(root)):
        with (out / f"{name}1668.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    generate(args.archive, args.out)
