"""Pair the same ordered promoter cohort across three retrospective target roles."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from intervention import verified
from refit_ledger import require
from rotation_profile_effects import (
    ARCHS, ARMS, CHANNELS, ENDPOINTS, EPOCHS, INITIAL, PREFLIGHT, PRIMARY, load,
)
from zsv import save

ROLES = ("val", "test", "zsv")
TURNS = range(3)


def align(panel):
    """Use cohort fingerprints, then independently check the expected cyclic permutation."""
    index = {(r["source"], r["channel"], r["method"], int(r["rotation"]), r["role"]): r
             for r in panel if r["role"] in ROLES}
    require(len(index) == 288 and len(panel) == 480, "Incomplete role fingerprints")
    for sp, channel in product(PRIMARY.values(), CHANNELS):
        seen = set()
        for t in TURNS:
            group = [index[sp, channel, arm, (t+2-j) % 3, role]
                     for arm in ARMS for j, role in enumerate(ROLES)]
            key = group[0]["order"]
            require(len(key) == 64 and key not in seen, "Repeated cohort")
            seen.add(key)
            for name in ("order", "n", "empty", "low", "middle", "high"):
                require(len({r[name] for r in group}) == 1, "Changed cohort or coverage")
            require(int(group[0]["n"]) == 281 and 0 <= int(group[0]["empty"]) < 281,
                    "Unexpected coverage")
            require(all(int(r["kin"]) == 0 for r in group
                        if r["method"] == "family" or r["role"] == "zsv"), "Unexpected exposure")
    return index


def common(curves):
    # Both policies and both modes at each rotation have equal weight.
    loss = np.array([[x["source_val"] for x in h] for h in curves])
    require(loss.shape == (12, EPOCHS) and np.isfinite(loss).all(), "Incomplete source curves")
    return int(loss.mean(axis=0).argmin())


def rotate(trio, t):
    return [trio[(t+2-j) % 3] for j in TURNS]


def contrast(trio, t):
    val, test, z = matched = rotate(trio, t)
    skill = [r["selection_skill"] for r in matched]
    distance = max(skill) - min(skill)
    learned = all(r["learned"] for r in matched)
    return dict(rotation=t, val_turn=(t+2) % 3, test_turn=(t+1) % 3,
                epochs=",".join(str(r["epoch"]) for r in matched),
                val=val["val"], test=test["test"], zsv=z["zsv"],
                gap=z["zsv"]-val["val"], test_gap=z["zsv"]-test["test"],
                absolute_gap=abs(z["zsv"]-val["val"]),
                absolute_test_gap=abs(z["zsv"]-test["test"]),
                original_gap=z["gap"], original_test_gap=z["test_gap"],
                distance=distance, learned=int(learned), eligible=int(learned and distance <= .05))


def paired(curves, coverage, endpoint, arm, joint):
    for t in TURNS:
        cohort = [r[k] for r, k in zip(rotate(coverage, t), ROLES)]
        empty = int(cohort[2]["empty"])
        n = 281 - (empty if endpoint == "shape" else 0)
        for j, h in enumerate(rotate(curves, t)):
            require(all(x["counts"][j] == n for x in h), "Misaligned score denominator")
            if arm == "family":
                require(all(x[ROLES[j]] == z["zsv"] and x["picked"] == z["picked"]
                            for x, z in zip(h, curves[t])), "Family fit drift")
    for stage, chosen in (("selected", [h[h[0]["picked"]-1] for h in curves]),
                          ("last", [h[-1] for h in curves]),
                          ("cycle", [h[joint] for h in curves])):
        rows = [contrast(chosen, t) for t in TURNS]
        for field in ("gap", "test_gap"):
            require(abs(sum(r[field]-r["original_"+field] for r in rows)) < 1e-10,
                    "Rotation changed the sum of signed gaps")
        for t, row in enumerate(rows):
            val, test, z = [r[k] for r, k in zip(rotate(coverage, t), ROLES)]
            yield dict(stage=stage, order=z["order"], total=281, empty=int(z["empty"]),
                       n=chosen[t]["counts"][2], val_kin=int(val["kin"]),
                       test_kin=int(test["kin"]), **row)


def evaluate(bank, index, archs):
    for arch, sp, start, ch, end in product(archs, PRIMARY.values(), INITIAL, CHANNELS, ENDPOINTS):
        assay, tissue = ch.split("_")
        groups = {(mode, arm): [bank[arch, t, sp, start, ch, end, mode, arm] for t in TURNS]
                  for mode, arm in product((assay, "shared"), ARMS)}
        joint = common([h for trio in groups.values() for h in trio])
        for (mode, arm), trio in groups.items():
            coverage = [{k: index[sp, ch, arm, t, k] for k in ROLES} for t in TURNS]
            for row in paired(trio, coverage, end, arm, joint):
                yield dict(arch=arch, source=sp, start=start, assay=assay, tissue=tissue,
                           endpoint=end, primary=int(sp == PRIMARY[assay]), mode=mode,
                           method=arm, **row)


def run(base, panel, out, composition=False):
    meta, rows = verified(panel)
    require(meta["scores_sha256"] == PREFLIGHT, "Wrong coverage panel")
    index = align(rows)
    archs = ARCHS[:1] if composition else ARCHS
    bank, replays = load(base, archs)
    results = list(evaluate(bank, index, archs))
    require(len(results) == 2304*len(archs), "Unexpected number of pairs")
    out.mkdir()
    save(out, results, internal=True, panel=PREFLIGHT, replays=replays, composition_only=composition)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "panel", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--composition", action="store_true")
    run(**vars(p.parse_args()))
