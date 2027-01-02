"""Paired tissue-level query intervals for the training draws of frozen PH."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from intervention import verified
from ph_fixed_draws import grid, REFERENCE
from ph_starts import ARMS, ORDER, PRIMARY, HEADS
from pilot_bootstrap import LABELS, REPEATS, ROLES, SEED, TISSUES, bootstrap
from profile_panel import sha
from refit_ledger import require
from zsv import save

FITS = {"human":"55d8db81567e0c0f170275cc765de4d1785efeef5f0c2f97bb553a902a861544",
        "mouse":"fd5013801c705fbe53ead05a94eea73c984cd02b6d4f2dca9b62d7152d179c04"}
STAGES = ("selected","last")
METRICS = ("zsv","gap","test_gap","absolute_gap","absolute_test_gap")


def training_frequency(value):
    count = float(value)
    require(count.is_integer() and 0 <= count <= 550, "Invalid training count")
    return count/550


def constant_loss(y_mean, p_mean):
    """Mean squared error of a constant prediction on binary labels."""
    return y_mean*(1-y_mean)+(y_mean-p_mean)**2


def ranges(v):
    require(v.shape==(REPEATS+1,) and np.isfinite(v).all(), "Invalid bootstrap")
    lo, hi = np.quantile(v[1:], [.025,.975])
    return v[0],lo,hi


def fetch(folder, source, labels):
    m, table = verified(folder)
    require(m["scores_sha256"]==FITS[source] and m["starts"]==REFERENCE[source]
            and m["order"]==ORDER and m["source"]==source and len(table)==6400, "Wrong experiment")
    assay = PRIMARY[source]
    seen = {}
    for d,arm,h,mode in grid(source):
        name = f"{d}_{arm}_{h}_{mode}"
        path = folder/name
        info, scores = verified(path)
        require(sha(path/"manifest.json")==m["receipts"][name] and
                sha(path/"predictions.npz")==info["files"]["predictions.npz"], "Changed forecasts")
        with np.load(path/"predictions.npz",allow_pickle=False) as pack:
            for stage in STAGES:
                ref, = (r for r in scores if r["stage"]==stage and r["assay"]==assay)
                require(ref["method"]==arm and int(ref["seed"])==h and int(ref["draw"])==d
                        and ref["mode"]==mode, "Changed keys")
                records = {r["tissue"]:r for r in table if r["folder"]==name and r["epoch"]==ref["epoch"]}
                require(set(records)==set(TISSUES), "Incomplete tissue scores")
                data = {}
                for role in ROLES:
                    ix = pack[role]
                    ids = pack["ids"][ix]
                    np.testing.assert_array_equal(seen.setdefault(role,ids),ids)
                    require(len(ids)==len(labels[role]) and set(ids)==labels[role].keys(), "Roster mismatch")
                    y = np.array([[int(labels[role][i][assay+"_"+t]) for t in TISSUES] for i in ids])
                    p = pack[assay+"_"+stage][ix]
                    freq = np.array([training_frequency(records[t]["train_positives"]) for t in TISSUES])
                    loss = (p-y)**2
                    null = (freq-y)**2
                    for k,values in ((role,loss),(role+"_null",null)):
                        np.testing.assert_allclose(values.mean(0),[float(records[t][k]) for t in TISSUES],
                                                   rtol=0,atol=1.e-10)
                    data[role] = np.stack((loss,null,p,y),axis=2)
                yield (d,h,mode,stage,arm), data


def effects(pair):
    row = {}
    def add(k,v):
        row[k],row[k+"_lo"],row[k+"_hi"] = ranges(v)
    for k in METRICS:
        add(k,pair[0][k][:,0]-pair[1][k][:,0])
    for name,arm in zip(("hf","family"),pair,strict=True):
        for role in ("val","test"):
            loss,null,p,y = arm[role].T
            add(name+"_"+role+"_null",null-loss)
            add(name+"_"+role+"_constant",constant_loss(y,p)-loss)
    return row


def run(folder, composition, source, out):
    info, rows = verified(composition)
    require(info["scores_sha256"]==LABELS and not out.exists(), "Changed labels or existing output")
    labels = {role:{int(r["index"]):r for r in rows if r["source"]==source and r["role"]==role}
              for role in ROLES}
    data = dict(fetch(folder,source,labels))
    require(len(data)==160, "Incomplete panel")
    seed = SEED+int(source=="human")
    results = []
    assay = PRIMARY[source]
    for d,h,mode,stage in product(range(1,11),HEADS[:2],(assay,"shared"),STAGES):
        # Same seed and identical ordered query groups in every fit.
        arrays = {r:np.stack([data[d,h,mode,stage,a][r] for a in ARMS],axis=1).reshape(len(labels[r]),-1)
                  for r in ROLES}
        boot = bootstrap(arrays,seed)
        for j,t in enumerate(TISSUES):
            pair = [{k:v.reshape(REPEATS+1,2,4,4)[:,i,j,:] for k,v in boot.items()} for i in range(2)]
            results.append(dict(source=source,assay=assay,draw=d,head=h,mode=mode,stage=stage,
                                tissue=t,**effects(pair)))
    require(len(results)==320,"Incomplete tissue contrasts")
    out.mkdir()
    save(out,results,seed=seed,repeats=REPEATS,labels=LABELS,fits=FITS[source],
         note="Pointwise conditional intervals. Reused target groups and fixed predictions.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder","composition","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--source",choices=PRIMARY,required=True)
    run(**vars(p.parse_args()))
