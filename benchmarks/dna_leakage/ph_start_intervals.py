"""Bootstrap query groups jointly over frozen PH starts, policies and checkpoints."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from intervention import verified
from ph_starts import ARMS, HEADS, ORDER, PILOT, PRIMARY, RANDOM, grid
from pilot_bootstrap import LABELS, REPEATS, ROLES, SEED, TISSUES, bootstrap
from profile_panel import sha
from refit_ledger import require
from zsv import save

STAGES = ("selected", "last")
ENCODERS = {"pretrained": ("pretrained",), "random": tuple(map(str, RANDOM))}


def collect(starts, pilot, labels, source):
    meta, records = verified(starts)
    assay = PRIMARY[source]
    require(meta["source"] == source and meta["order"] == ORDER and meta["pilot"] == PILOT
            and meta["commit"].startswith("8bceb38") and len(records) == 48, "Unexpected PH ledger")
    roster, data = {}, {}
    for config, row in zip(grid(source), records):
        enc, head, arm, mode, _, reused, folder = config
        encoder = "pretrained" if enc is None else str(enc)
        require((row["folder"], row["method"], row["mode"], row["encoder"], int(row["head"]),
                 int(row["reused"])) == (folder, arm, mode, encoder, head, reused), "Changed fit grid")
        path = (pilot if reused else starts)/folder
        m, scores = verified(path)
        require(m["scores_sha256"] == row["scores"] and m["order_sha256"] == ORDER
                and m["start_encoder"] == m["final_encoder"] == row["encoder_sha"]
                and m["start_head"] == row["head_sha"] and m["updates"] == 440, "Changed fit")
        f = path/"predictions.npz"
        require(sha(f) == row["predictions"] == m["files"][f.name], "Prediction hash mismatch")
        with np.load(f, allow_pickle=False) as pack:
            for stage in STAGES:
                ref, = (r for r in scores if r["stage"] == stage and r["assay"] == assay)
                require(ref["zsv_kin"] == "0" and ref["method"] == arm and ref["mode"] == mode
                        and ref["source"] == source and ref["tune"] == "0", "Unexpected model")
                key = (head, encoder, mode, arm, stage)
                p = pack[assay+"_"+stage]
                require(p.shape == (len(pack["ids"]), 4) and p.min() >= 0 and p.max() <= 1,
                        "Invalid probabilities")
                data[key] = {}
                for role in ROLES:
                    ix = pack[role]
                    ids = pack["ids"][ix]
                    np.testing.assert_array_equal(roster.setdefault(role, ids), ids)
                    require(len(ids) == len(labels[role]) and set(ids) == labels[role].keys(),
                            "Repeated or missing group")
                    y = np.array([[int(labels[role][i][assay+"_"+t]) for t in TISSUES] for i in ids])
                    loss = np.square(p[ix]-y).mean(axis=1)
                    require(abs(loss.mean()-float(ref[role])) < 1e-10, "Unreproduced loss")
                    data[key][role] = loss
    require(len(data) == 96, "Incomplete stage grid")
    return meta["scores_sha256"], data


def differences(boot, keys, assay):
    """Average fit-level differences. Never pool predictions or take abs after averaging."""
    index = {k:i for i,k in enumerate(keys)}
    require(len(keys) == len(index), "Duplicate fit")
    modes = (assay, "shared")
    blocks = {}
    for origin, mode, arm, stage in product(ENCODERS, modes, ARMS, STAGES):
        cols = [index[h,e,mode,arm,stage] for h,e in product(HEADS, ENCODERS[origin])]
        blocks[origin,mode,arm,stage] = {k:v[:,cols].mean(1) for k,v in boot.items()}
    for axis, pos, levels in (("filter",2,ARMS), ("mode",1,modes),
                              ("initialization",0,("random","pretrained"))):
        for key in product(ENCODERS, modes, ARMS):
            if key[pos] != levels[0]:
                continue
            other = key[:pos]+(levels[1],)+key[pos+1:]
            effects = {}
            for stage in STAGES:
                a, b = blocks[key+(stage,)], blocks[other+(stage,)]
                effects[stage] = {k:a[k]-b[k] for k in boot}
            effects["selected_minus_last"] = {k:effects["selected"][k]-effects["last"][k] for k in boot}
            for stage, deltas in effects.items():
                row = dict(axis=axis, origin=key[0], mode=key[1], method=key[2],
                           alternative=levels[1], stage=stage)
                for k, v in deltas.items():
                    lo, hi = np.quantile(v[1:], [.025,.975])
                    row.update({k:v[0], k+"_low":lo, k+"_high":hi})
                yield row


def verify_pilot(path, source, boot, keys):
    """Recover the original frozen PH intervals for the first readout and encoder."""
    meta, rows = verified(path)
    require(meta["seed"] == SEED+int(source == "human") and meta["repeats"] == REPEATS,
            "Changed pilot resampling")
    count = 0
    for r in rows:
        if (r["arch"], r["tune"], r["assay"], r["axis"]) != ("ph", "0", PRIMARY[source], "method"):
            continue
        enc = ENCODERS[r["origin"]][0]
        mode = r["assay"] if r["mode"] == "single" else "shared"
        i,j = [keys.index((HEADS[0], enc, mode, arm, r["stage"])) for arm in ARMS]
        for k,v in boot.items():
            d = v[:,i]-v[:,j]
            np.testing.assert_allclose([d[0], *np.quantile(d[1:], [.025,.975])],
                                       [float(r[k+s]) for s in ("","_low","_high")], rtol=0, atol=1e-10)
        count += 1
    require(count == 8, "Missing reference contrasts")
    return meta["scores_sha256"]


def run(starts, pilot, composition, reference, source, out):
    info, rows = verified(composition)
    require(info["scores_sha256"] == LABELS, "Unexpected target labels")
    labels = {role:{int(r["index"]):r for r in rows if r["source"] == source and r["role"] == role}
              for role in ROLES}
    digest, data = collect(starts, pilot, labels, source)
    keys = sorted(data)
    seed = SEED+int(source == "human")
    boot = bootstrap({role:np.column_stack([data[k][role] for k in keys]) for role in ROLES}, seed)
    ref = verify_pilot(reference, source, boot, keys)
    results = [dict(r, source=source) for r in differences(boot, keys, PRIMARY[source])]
    require(len(results) == 36, "Incomplete contrasts")
    out.mkdir()
    save(out, results, starts=digest, reference=ref, labels=LABELS, seed=seed, repeats=REPEATS,
         note="Pointwise paired intervals conditional on the original queries, starts and fits.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("starts","pilot","composition","reference","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--source", choices=PRIMARY, required=True)
    run(**vars(p.parse_args()))
