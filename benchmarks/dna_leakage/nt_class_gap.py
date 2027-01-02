"""Audit class prevalence and conditional Brier gaps for archived NT-v2 predictions."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from forecast_pairing import ARMS, BASE, LEDGER, groups, scores
from intervention import verified
from nt_transfer_audit import TISSUES
from profile_panel import sha
from quantitative_contrasts import same
from quantitative_fit import membership
from quantitative_grid import GROUPS, locked, plan
from quantitative_metrics import EVALUATION
from refit_ledger import SLOTS, require, verify_series
from tissue_diagnostic import auc
from zsv import save

KEY = ("source", "method", "mode", "assay", "tissue", "tune", "stage")


def conditional(y, p, ids):
    y, p, ids = map(np.asarray, (y, p, ids))
    if (y.ndim != 1 or y.shape != p.shape or y.shape != ids.shape or set(y) != {0, 1}
            or not np.all((0 <= p) & (p <= 1))):
        raise ValueError("Both classes and aligned probabilities required")
    losses = np.square(y.astype(float) - p.astype(float))
    pos = y == 1
    n0, n1 = len(set(ids[~pos])), len(set(ids[pos]))
    a, b = losses[~pos].mean(), losses[pos].mean()
    return dict(n=len(y), positives=int(pos.sum()), groups=len(set(ids)), groups0=n0, groups1=n1,
                prevalence=pos.mean(), loss=losses.mean(), negative=a, positive=b, equal=(a+b)/2)


def split_gap(z, v):
    """Symmetric difference of mixtures. The midpoint is diagnostic only."""
    p = (z["prevalence"] + v["prevalence"]) / 2
    mixture = (z["prevalence"] - v["prevalence"]) * (
        z["positive"] - z["negative"] + v["positive"] - v["negative"]) / 2
    within = p*(z["positive"]-v["positive"]) + (1-p)*(z["negative"]-v["negative"])
    gap = z["loss"] - v["loss"]
    same(gap, mixture + within)
    return dict(gap=gap, mixture=mixture, within=within, equal_gap=z["equal"]-v["equal"])


def evaluate(row, cohort, q, local, exposure, f):
    assay, tissue = row["assay"], row["tissue"]
    pred = f[assay+"_"+row["stage"]][:, TISSUES.index(tissue)].astype(float)
    obs = {}
    out = {k: row[k] for k in ("slot", *KEY, "epoch", "vt")}
    for role in EVALUATION:
        y = np.array([int(cohort[i][assay+"_"+tissue]) for i in q[role]], dtype=float)
        p = pred[local[role]]
        ids, _, actual = exposure[role]
        values = conditional(y, p, ids)
        same(values["loss"], row[role])
        same(values["positives"], row[role+"_positives"])
        same(auc(y, p), row[role+"_auc"])
        same(actual.sum(), row[role+"_kin"])
        obs[role] = values
        out.update({role+"_"+k:v for k,v in values.items()})
    for role in ("val", "test"):
        out.update({role+"_"+k:v for k,v in split_gap(obs["zsv"], obs[role]).items()})
    same(out["val_gap"], row["gap"])
    return out


def slot_rows(nt, cohort, records, slot, *, score=evaluate):
    folder = nt / f"slot_{slot}"
    ledger = {(r["source"], r["method"]):r for r in records if r["slot"] == slot}
    plans = plan(cohort, slot)
    anchors = {t["source"]:q for t,q in plans if t["method"] == BASE}
    samples = {}
    for tag,q in plans:
        sp, method = tag["source"], tag["method"]
        if method not in ARMS:
            continue
        ref = ledger[sp, method]
        require(all(str(ref[k]) == str(v) for k,v in tag.items()), "Changed full assignment")
        samples[sp, method] = (q, membership(q, len(cohort[0])), groups(q, anchors[sp], cohort[2], method))
    pending = defaultdict(list)
    keys = set()
    for r in scores(folder, next(iter(ledger.values()))):
        key = tuple(r[k] for k in KEY)
        require(key not in keys and r["origin"] == "pretrained" and int(r["slot"]) == slot,
                "Unexpected NT-v2 readout")
        keys.add(key)
        require(r["assignment"] == ledger[key[:2]]["assignment"], "Different saved assignment")
        pending[key[:3]+(r["tune"],)].append(r)
    require(len(keys) == 256 and len(pending) == 24, "Incomplete NT-v2 panel")
    for (sp, method, mode, tune), batch in sorted(pending.items()):
        q, (ids, local), exposure = samples[sp, method]
        cell = folder / ("transfer_"+sp) / f"pretrained_{method}_{mode}_{tune}"
        state, _ = verified(cell)
        path = cell / "predictions.npz"
        require(sha(path) == state["files"]["predictions.npz"], "Changed NT-v2 predictions")
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["ids"], ids)
            for k, ix in local.items():
                np.testing.assert_array_equal(f[k], ix)
            for row in batch:
                yield score(row, cohort[0], q, local, exposure, f)


def run(root, mapping, reference, ledger, nt, out):
    if out.exists():
        raise FileExistsError(out)
    info, records = verified(ledger)
    require(info["scores_sha256"] == LEDGER and info["graph"] == GROUPS, "Changed ledger")
    for r in records:
        r["slot"] = int(r["slot"])
    verify_series(records)
    cohort = locked(root, mapping, reference)
    require(cohort[-1] == info["assignment_source"], "Changed baseline")
    output = []
    for slot in SLOTS:
        output.extend(slot_rows(nt, cohort, records, slot))
        print(slot, len(output), flush=True)
    require(len(output) == 5120, "Incomplete score inventory")
    out.mkdir()
    save(out, output, ledger=LEDGER, graph=GROUPS, slots=list(SLOTS),
         note="Fixed probabilities. No refit or selection by external labels. Equal class weights are diagnostic.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "mapping", "reference", "ledger", "nt", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
