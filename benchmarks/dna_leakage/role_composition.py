"""Trace prevalence back to the original, already scored transfer queries."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from intervention import verified
from quantitative_grid import GROUPS, SOURCES, locked, plan
from refit_ledger import SLOTS, require
from tissue_data import ASSAYS, TISSUES
from zsv import save

SCORES = "9325dc8f60938ca9fd00f3f7f1e4ba9ac4f56d4e2528e823887874a1e5176550"
ROLES = ("val", "test", "zsv")


def counts(original, blocks, indices):
    """Each original role has a single representative per expanded group."""
    if len(set(blocks[i] for i in original)) != len(original):
        raise ValueError("Nonunique baseline group")
    bins = Counter(indices)
    if len(indices) != len(original) or not bins.keys() <= set(original):
        raise ValueError("Unexpected resampling frame")
    return [bins[i] for i in original]


def context(rows, blocks):
    require(len(rows) == len(blocks), "Unaligned graph")
    size, species, mgi = Counter(blocks), defaultdict(set), defaultdict(set)
    for r, b in zip(rows, blocks):
        species[b].add(r["species"])
        if r["mgi"]:
            mgi[r["mgi"]].add(r["species"])
    for r, b in zip(rows, blocks):
        dna = r["dna"]
        yield dict(panel_size=size[b], other_species=int(len(species[b]) > 1),
                   mgi_present=int(bool(r["mgi"])), paired_mgi=int(len(mgi[r["mgi"]]) > 1),
                   historical=r.get("past","NA"), gc=dna.count("G")+dna.count("C"),
                   cpg=dna.count("CG"))


def run(root, mapping, reference, scores, out):
    if out.exists():
        raise FileExistsError(out)
    info, readouts = verified(scores)
    require(info["scores_sha256"] == SCORES and info["graph"] == GROUPS, "Unknown class scores")
    cohort = locked(root, mapping, reference)
    rows, data, blocks, _, ref = cohort
    meta = list(context(rows, blocks))
    values = {}
    for r in readouts:
        for role in ROLES:
            key = int(r["slot"]), r["source"], role, r["assay"]+"_"+r["tissue"]
            val = tuple(int(r[role+"_"+k]) for k in ("n", "groups", "positives"))
            require(values.setdefault(key, val) == val, "Unpaired class counts")
    labels = [a+"_"+t for a in ASSAYS for t in TISSUES]
    require(len(values) == len(SLOTS)*len(SOURCES)*len(ROLES)*len(labels), "Missing readout")
    draws = {slot:plan(cohort, slot) for slot in SLOTS}
    output = []
    for sp in SOURCES:
        for role in ROLES:
            ids = data[sp+"_"+role]
            y = np.array([[int(rows[i][k]) for k in labels] for i in ids])
            require(set(y.ravel()) <= {0, 1}, "Expected binary data")
            weights = {}
            for slot, plans in draws.items():
                samples = [q[role] for tag, q in plans if tag["source"] == sp]
                require(len(samples) == 4 and all(np.array_equal(samples[0], x) for x in samples),
                        "Different evaluation samples")
                w = counts(ids, blocks, samples[0])
                for k, n in zip(labels, np.asarray(w) @ y):
                    require(values[slot, sp, role, k] == (sum(w), np.count_nonzero(w), n),
                            "Changed label totals")
                weights["slot_"+str(slot)] = w
            for j, i in enumerate(ids):
                require(rows[i]["species"] != sp and (i >= 8500) == (role == "zsv"), "Changed role")
                output.append(dict(source=sp, role=role, index=int(i), **meta[i],
                                   **dict(zip(labels,y[j])), **{k:v[j] for k,v in weights.items()}))
    out.mkdir()
    save(out, output, scores=SCORES, graph=GROUPS, reference=ref, slots=list(SLOTS),
         note="Membership in the archived panel only. Missing historical flag is not an absence of contact.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "mapping", "reference", "scores", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
