"""Paired query uncertainty across fixed-query training draws and multiplicity controls."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from fixed_query_intervals import (ARMS, CHANNELS, DRAWS, ENDPOINTS, INITIAL, PRIMARY, SEED, STAGES,
                                   assignments, forecasts, key, locked, panel, require, role_estimates,
                                   sample_queries, save, sha, summary, verified)
from fixed_support_fit import PANEL, PREFLIGHT, TARGET, plan


def read_table(path, meta, name):
    f = path/(name+".tsv")
    require(sha(f) == meta[name], "Changed "+name)
    with f.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def inputs(base, cohort, draw):
    original = base/f"kraken1641_{draw}"
    replay = base/f"draw1648_{draw}"
    control = base/f"balanced1707_{draw}"
    m, models = verified(original)
    r, _ = verified(replay)
    g, gates = verified(base/f"eligible1703_{draw}")
    c, paired = verified(control)
    require(m["reference"] == cohort[-1] and m["targets"] == c["targets"] == TARGET
            and m["scores_sha256"] == g["fit"] == r["fit"] == c["original"]
            and r["scores_sha256"] == g["replay"] and r["observed"] == g["observed"]
            and c["support"] == PANEL and not g["diagnostic"], "Different fixed experiment")
    for record in (r,g,c):
        require(record["draw"] == draw and record["host"].split(".")[0] == "kraken"
                and record["preflight"] == PREFLIGHT, "Wrong draw or host")
    allocation = [(t,q) for t,q in assignments(cohort) if t["draw"] == draw]
    balanced = plan(cohort, base/"fixed1640", base/"support1706", draw)
    yield "original", allocation, models, read_table(replay,r,"observed"), gates, g["scores_sha256"]
    yield "balanced", balanced, read_table(control,c,"fits"), read_table(control,c,"observed"), paired, c["scores_sha256"]


def location(base, draw, series, record):
    if series == "original":
        require("reuse" not in record, "Unexpected reuse")
    else:
        require(series == "balanced" and record["reuse"] in ("0","1"), "Invalid control")
        require((record["reuse"] == "1") == (record["assignment"] == record["prior"]),
                "Changed model cannot be reused")
        if record["reuse"] == "0":
            return base/f"balanced1707_{draw}"
    return base/f"kraken1641_{draw}"


def evaluate(base, draw, cohort, targets, weights, series, allocation, models, observed, gates):
    plans = {(t["source"],t["method"]):(t,q) for t,q in allocation}
    fits = {(r["source"],r["method"],r["start"],r["mode"]):r for r in models}
    obs = {key(r)+(r["mode"],r["method"]):r for r in observed}
    effects = {key(r)+(r["condition"],):r for r in gates if r["axis"] == "filter"}
    require((len(plans),len(fits),len(obs),len(effects)) == (4,24,768,384), "Incomplete panel")
    for assay,sp in PRIMARY.items():
        queries = {a:plans[sp,a][1] for a in ARMS}
        for q in queries.values():
            for k, ids in weights[sp][0].items():
                np.testing.assert_array_equal(q[k],ids)
        for start,mode in product(map(str,INITIAL),(assay,"shared")):
            data = {}
            for arm in ARMS:
                rec = fits[sp,arm,start,mode]
                require(rec["assignment"] == plans[sp,arm][0]["assignment"]
                        and int(rec["draw"]) == draw, "Wrong fit assignment")
                folder = location(base,draw,series,rec)
                data[arm] = forecasts(folder,rec,queries[arm],len(cohort[0]))
            for ch,e,s in product(CHANNELS,ENDPOINTS,STAGES):
                if not ch.startswith(assay+"_"):
                    continue
                tissue = ch.split("_")[1]
                k = sp,start,assay,tissue,e,s
                pair = []
                for arm in ARMS:
                    local,preds = data[arm]
                    pred = preds["_".join((ch,e,s))]
                    pair.append(role_estimates(targets,ch,e,pred,queries[arm],local,weights[sp][1],
                                               obs[k+(mode,arm)]))
                yield dict(draw=draw,series=series,source=sp,start=start,assay=assay,tissue=tissue,
                           endpoint=e,stage=s,mode=mode,**summary(pair,effects[k+(mode,)]))


def run(root, mapping, reference, targets, base, out):
    cohort = locked(root,mapping,reference)
    outcomes,digest = panel(targets)
    require(digest == TARGET and not out.exists(), "Changed targets or output already present")
    outcomes = tuple(np.asarray(v,dtype=float) if i<2 else v for i,v in enumerate(outcomes))
    weights = {}
    for sp in PRIMARY.values():
        q = {t["method"]:v for t,v in assignments(cohort) if t["draw"]==0 and t["source"]==sp}
        weights[sp] = ({k:v for k,v in q[ARMS[0]].items() if k!="train"},sample_queries(cohort[2],q,sp))
    results, receipts = [], {}
    for draw in range(1,11):
        for series,allocation,models,obs,gates,receipt in inputs(base,cohort,draw):
            print(draw,series,flush=True)
            receipts[f"{series}_{draw}"] = receipt
            rows = list(evaluate(base,draw,cohort,outcomes,weights,series,allocation,models,obs,gates))
            require(len(rows) == 128, "Unexpected number of filter contrasts")
            results.extend(rows)
    require(len(results) == 2560 and len(receipts) == 20, "Missing training draw")
    out.mkdir()
    save(out,results,receipts=receipts,targets=digest,seed=SEED,draws=DRAWS,
         note="Pointwise conditional query intervals. Shared query draws. No pooling of training resamples.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","targets","base","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
