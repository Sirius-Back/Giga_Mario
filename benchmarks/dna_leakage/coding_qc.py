"""Recheck train class support and external errors against a train-only intercept."""
import argparse
from pathlib import Path

import numpy as np

from intervention import verified
from zsv import save


def check(code, pred, target, roles):
    tr, z = roles == "train", roles == "zsv"
    if not tr.any() or not z.any() or not np.isfinite(target).all():
        raise ValueError("Missing role or target")
    counts = [int((code[tr] == b).sum()) for b in (0, 1)]
    if not min(counts):
        raise ValueError("Missing training class")
    recall = [float((pred[tr][code[tr] == b] == b).mean()) for b in (0, 1)]
    baseline = float(np.mean((target[z] - target[tr].mean()) ** 2))
    return dict(train_neg=counts[0], train_pos=counts[1], recall0=recall[0],
                recall1=recall[1], null_mse=baseline)


def run(coding, out):
    meta, scores = verified(coding)
    rows = []
    for r in scores:
        if r["status"] != "ok" or r["model"] != "aa_ridge":
            continue
        key = {k: r[k] for k in ("kind", "panel", "method")}
        folder = coding / f"{r['kind']}_{r['panel']}"
        with np.load(folder / "truth.npz") as y, np.load(folder / (r["method"] + ".npz")) as f:
            info = check(y["code"], f["aa_ridge"], y["gc3"], f["roles"])
            z = f["roles"] == "zsv"
            if r.get("null_mse"):
                np.testing.assert_allclose(float(r["null_mse"]), info["null_mse"], atol=1e-12, rtol=0)
            for name in ("gc3_ols", "gc3_ridge"):
                error = float(np.mean((y["gc3"][z] - f[name][z]) ** 2))
                ref, = (a for a in scores if a["model"] == name and all(a[k] == v for k,v in key.items()))
                np.testing.assert_allclose(float(ref["zsv"]), error, atol=1e-12, rtol=0)
                info[name + "_gain"] = info["null_mse"] - error
            info["fit_ok"] = int(float(r["train"]) >= .90 and min(info["recall0"], info["recall1"]) > 0)
            rows.append(key | info)
    if not rows or len(rows) * 4 != sum(r["status"] == "ok" for r in scores):
        raise ValueError("Incomplete panel")
    out.mkdir(parents=True, exist_ok=False)
    save(out, rows, coding=meta["scores_sha256"])
    print(len(rows), "fits", sum(r["fit_ok"] for r in rows), "pass",
          sum(r["gc3_ols_gain"] > 0 for r in rows), "OLS better than intercept")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("coding", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
