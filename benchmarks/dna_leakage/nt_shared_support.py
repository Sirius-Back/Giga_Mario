"""Evaluate the existing NT forecasts on shared composition strata of all three roles."""
import argparse
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from intervention import verified
from nt_class_gap import KEY, evaluate, slot_rows
from nt_transfer_audit import TISSUES
from quantitative_contrasts import same
from quantitative_grid import GROUPS, locked
from quantitative_metrics import EVALUATION
from refit_ledger import SLOTS, require, verify_series
from role_composition import SCORES
from role_history import COMPOSITION, LEDGER
from zsv import save


def stratum(r):
    paired, gc, cpg = (int(r[k]) for k in ("paired_mgi","gc","cpg"))
    require(paired in (0,1) and 0<=2*cpg<=gc<=300, "Invalid composition")
    return paired, gc//15, cpg//5


def balance(keys):
    """Each role contributes the minimum count in each common stratum."""
    require(set(keys)==set(EVALUATION), "Expected all three roles")
    counts = {k:Counter(v) for k,v in keys.items()}
    common = counts["val"] & counts["test"] & counts["zsv"]
    mass = sum(common.values())
    require(mass>0, "No shared support")
    weights = {}
    for k, bins in keys.items():
        w = np.array([common[b]/counts[k][b] for b in bins],dtype=float)
        same(w.sum(),mass)
        weights[k] = w/mass
    return weights, mass, len(common)


def effective(ids, w):
    """Repeated copies of a group have a single total weight."""
    require(len(ids)==len(w) and (w>=0).all(), "Invalid group weights")
    same(w.sum(),1.)
    _, inv = np.unique(ids, return_inverse=True)
    total = np.bincount(inv, weights=w)
    return int(np.count_nonzero(total)), float(1/(total@total))


def readout(row, cohort, q, local, exposure, f, *, meta, cache, original):
    base = evaluate(row, cohort, q, local, exposure, f)
    slot, sp = int(row["slot"]),row["source"]
    old = original[(slot, *(str(row[k]) for k in KEY))]
    if sp not in cache:
        strata = {}
        for role in EVALUATION:
            freq = Counter(q[role])
            require(all(meta[i]["role"]==role and meta[i]["source"]==sp
                        and int(meta[i]["slot_"+str(slot)])==n for i,n in freq.items()),
                    "Unexpected support")
            strata[role] = [stratum(meta[i]) for i in q[role]]
        cache[sp] = balance(strata)
    weights,mass,bins = cache[sp]
    result = dict(slot=slot,**{k:row[k] for k in KEY},epoch=row["epoch"],mass=mass,bins=bins)
    require(str(row["epoch"])==old["epoch"], "Different checkpoint")
    a = row["assay"]
    t = row["tissue"]
    for role in EVALUATION:
        name = role+"_loss"
        same(base[name],old[name])
        y = np.array([int(cohort[i][a+"_"+t]) for i in q[role]])
        p = f[a+"_"+row["stage"]][local[role],TISSUES.index(t)].astype(float)
        ids, _, kin = exposure[role]
        w = weights[role]
        n, eff = effective(ids, w)
        result.update({role+"_n":len(w),role+"_groups":n,role+"_effective":eff,
                       role+"_kin":w@kin,role+"_prevalence":w@y,role+"_raw":base[name],
                       name:w@np.square(p-y)})
    for role in ("val","test"):
        gap = result["zsv_loss"]-result[role+"_loss"]
        result[role+"_gap"] = gap
        result[role+"_absolute"] = abs(gap)
    return result


def run(root, mapping, reference, ledger, nt, composition, scores, out):
    if out.exists():
        raise FileExistsError(out)
    info, records = verified(ledger)
    cm, covariates = verified(composition)
    sm, saved = verified(scores)
    require(info["scores_sha256"]==LEDGER and cm["scores_sha256"]==COMPOSITION
            and sm["scores_sha256"]==SCORES and sm["graph"]==cm["graph"]==info["graph"]==GROUPS,
            "Unregistered data")
    meta = {int(r["index"]):r for r in covariates}
    original = {(int(r["slot"]),*(r[k] for k in KEY)):r for r in saved}
    require(len(meta)==2264 and len(original)==5120, "Incomplete inputs")
    for r in records:
        r["slot"] = int(r["slot"])
    verify_series(records)
    cohort = locked(root, mapping, reference)
    require(cohort[-1]==info["assignment_source"]==cm["reference"], "Changed original roles")
    output = []
    for slot in SLOTS:
        score = partial(readout, meta=meta, cache={}, original=original)
        output.extend(slot_rows(nt, cohort, records, slot, score=score))
        print(slot,len(output),flush=True)
    require(len(output)==5120, "Missing readouts")
    out.mkdir()
    save(out,output,ledger=LEDGER,composition=COMPOSITION,original=SCORES,graph=GROUPS,slots=list(SLOTS),
         note="All three roles use identical stratum weights. No change to fitting or original gates.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","ledger","nt","composition","scores","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
