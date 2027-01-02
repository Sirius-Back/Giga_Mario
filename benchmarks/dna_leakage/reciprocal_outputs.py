"""Audit selected readout predictions by tissue without changing any checkpoints."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib

import numpy as np
from scipy.stats import rankdata

from external_fit import ROLES, select
from frozen_tissue import load, COHORT, EXTERNAL
from intervention import verified
from tissue_data import ASSAYS, TISSUES
from tissue_rebuild import GROUPS, directory
from zsv import save


def evaluate(obs, pred, mu):
    if (obs.shape != pred.shape or obs.ndim != 2 or obs.shape[1] != len(TISSUES)
            or not np.isin(obs, [0, 1]).all() or not ((pred >= 0) & (pred <= 1)).all()):
        raise ValueError("Invalid tissue forecast")
    pos = obs.sum(0)
    den = pos * (len(obs) - pos)
    numer = (rankdata(pred, axis=0)*obs).sum(0) - pos*(pos+1)/2
    auc = np.divide(numer, den, out=np.full(pos.shape, np.nan), where=den > 0)
    return dict(loss=np.square(obs-pred).mean(0), null=np.square(obs-mu).mean(0),
                auc=auc, positives=pos)


def per_output(ref, y, pred, q):
    mu = y[q["train"]].mean(0)
    stats = {}
    for role, indices in q.items():
        stats[role] = evaluate(y[indices], pred[indices], mu)
        for k in ("loss", "null", "auc"):
            suffix = "" if k == "loss" else "_"+k
            if not np.isclose(stats[role][k].mean(), float(ref[role+suffix]),
                              rtol=0, atol=1e-10, equal_nan=True):
                raise ValueError("Stored metric mismatch: "+role+suffix)
    for i, tissue in enumerate(TISSUES):
        rec = {k:ref[k] for k in ("draw","source","order","method","mode","assay","epoch")}
        rec["tissue"] = tissue
        for role, values in stats.items():
            for k, v in values.items():
                rec[role+("" if k == "loss" else "_"+k)] = v[i]
        rec["gap"] = rec["zsv"]-rec["val"]
        rec["vt"] = int(all(rec[k]<rec[k+"_null"] and rec[k+"_auc"]>.5 for k in ("val","test")))
        rec["pass_skill"] = int(rec["vt"] and rec["zsv_auc"]>.5 and
                                all(rec[k]<rec[k+"_null"] for k in ROLES))
        yield rec


def run(root, archive, out):
    meta, scores = verified(archive)
    if (meta["graph"],meta["cohort"],meta["external"]) != (GROUPS,COHORT,EXTERNAL):
        raise ValueError("Wrong graph or cohort")
    rows, _ = load(root)
    y = np.array([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in rows], float)
    grouped = defaultdict(lambda: defaultdict(list))
    seen = set()
    for rec in scores:
        if rec["stage"] != "selected":
            continue
        j = int(rec["draw"])
        name = f"refit_{j:04d}" if j >= 0 else "fixed_"+rec["order"]
        folder = directory(rec["source"],rec["method"],rec["mode"])
        key = name, folder, rec["assay"]
        if key in seen:
            raise ValueError("Repeated prediction")
        seen.add(key)
        grouped[name][folder].append(rec)
    if len(seen) != (16384 if meta["traditional"] else 7168):
        raise ValueError("Incomplete selected grid")
    result = []
    for i,(name, groups) in enumerate(grouped.items()):
        with ZipFile(archive/(name+".zip")) as z:
            for folder, refs in groups.items():
                with np.load(BytesIO(z.read(folder+"/predictions.npz"))) as f:
                    ids = f["ids"]
                    q = {k:f[k] for k in ROLES}
                    digest = hashlib.sha256(b"".join(ids[q[k]].astype("<i8").tobytes() for k in ROLES))
                    for ref in refs:
                        if digest.hexdigest() != ref["assignment"]:
                            raise ValueError("Forecast assignment mismatch")
                        assay = ref["assay"]
                        result.extend(per_output(ref, y[ids][:,select(assay)],
                                                 f[assay+"_selected"].astype(float), q))
        if i%50 == 0:
            print(name,len(result),flush=True)
    out.mkdir(exist_ok=False)
    save(out, result, model=meta["model"], primary=meta["scores_sha256"], graph=GROUPS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","archive","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
