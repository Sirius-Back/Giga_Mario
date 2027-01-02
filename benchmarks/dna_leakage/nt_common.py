"""Source-only common stopping sensitivity for paired NT transfer fits."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np

from external_fit import gate
from intervention import verified
from nt_transfer import EPOCHS, FILTERS, allocation, table
from nt_transfer_audit import check_metrics, contrasts, read, replay_epochs
from tissue_data import ASSAYS
from tissue_fit import MODES
from tissue_rebuild import SOURCES
from zsv import save


def common_epoch(traces,epochs=EPOCHS):
    """Use one assay, direction, initialization and optimization regime at a time."""
    if len(traces)!=4:
        raise ValueError("Need four matched learning curves")
    losses=[]
    for curve in traces:
        if len(curve)!=epochs or {int(r["epoch"]) for r in curve}!=set(range(1,epochs+1)):
            raise ValueError("Missing or repeated epoch")
        losses.append([float(r["source_val"]) for r in sorted(curve,key=lambda r:int(r["epoch"]))])
    x=np.asarray(losses)
    if not np.isfinite(x).all() or np.any((x<0)|(x>1)):
        raise ValueError("Invalid source losses")
    return int(np.argmin(x.mean(axis=0)))+1


def diagnostic(row):
    stats={k:float(v) for k,v in row.items() if k not in ("epoch","assay")}
    if int(row["pass_skill"])!=int(gate(stats)):
        raise ValueError("Inconsistent learning check")
    for role,key in (("val","gap"),("test","test_gap")):
        np.testing.assert_allclose(stats[key],stats["zsv"]-stats[role],atol=1e-12,rtol=0)
    vt=int(all(stats[k]<stats[k+"_null"] and stats[k+"_auc"]>.5 for k in ("val","test")))
    return dict(stats,vt=vt,pass_skill=int(row["pass_skill"]))


def run(pilot,audit,out):
    if out.exists():
        raise FileExistsError(out)
    meta,_=verified(audit)
    slot=meta.get("slot",0)
    origins,seed=allocation(slot)
    if hashlib.sha256((audit/"macro.tsv").read_bytes()).hexdigest()!=meta["files"]["macro.tsv"]:
        raise ValueError("Macro score digest mismatch")
    scores=read(audit/"macro.tsv")
    ix={(r["source"],r["origin"],int(r["tune"]),r["assay"],r["mode"],r["method"],r["stage"]):r
        for r in scores}
    if len(ix)!=len(scores) or len(ix)!=64*len(origins):
        raise ValueError("Incomplete paired audit")
    groups=defaultdict(dict)
    hashes={}
    for sp in SOURCES:
        folder=pilot/("transfer_"+sp)
        top,_=verified(folder)
        if top["scores_sha256"]!=meta["inputs"][sp] or top["head_seed"]!=seed:
            raise ValueError("Wrong pilot or seed")
        for origin in origins:
            for tune in (0,1):
                for mode in MODES:
                    for arm in FILTERS:
                        path=folder/f"{origin}_{arm}_{mode}_{tune}"
                        info,fit_scores=verified(path)
                        history=path/"history.tsv"
                        digest=hashlib.sha256(history.read_bytes()).hexdigest()
                        if digest!=info["files"]["history.tsv"] or info["commit"]!=top["commit"]:
                            raise ValueError("History or revision mismatch")
                        hashes[str(path.relative_to(pilot))]=digest
                        trace=read(history)
                        assays=[a for a in ASSAYS if mode in (a,"shared")]
                        anchors=replay_epochs(trace,assays)
                        for a in assays:
                            key=(sp,origin,tune,a)
                            for stage in ("selected","last"):
                                r=ix[key+(mode,arm,stage)]
                                anchor=anchors[a,stage]
                                check_metrics(r,dict(epoch=int(anchor["epoch"]),slot=slot,seed=seed,
                                                     **diagnostic(anchor)))
                                saved,=[s for s in fit_scores if s["assay"]==a and s["stage"]==stage]
                                if saved["assignment"]!=r["assignment"]:
                                    raise ValueError("Wrong allocation")
                            groups[key][mode,arm]=[s for s in trace if s["assay"]==a]
    rows=[]
    for (sp,origin,tune,a),curves in sorted(groups.items()):
        epoch=common_epoch(list(curves.values()))
        for (mode,arm),curve in curves.items():
            r,=[s for s in curve if int(s["epoch"])==epoch]
            rows.append(dict(slot=slot,seed=seed,source=sp,origin=origin,tune=tune,assay=a,
                             mode=mode,method=arm,epoch=epoch,stage="common",tissue="macro",**diagnostic(r)))
    result=contrasts(rows)
    if len(result)!=8*len(origins):
        raise ValueError("Incomplete common-epoch grid")
    out.mkdir()
    table(out/"macro.tsv",rows)
    save(out,result,slot=slot,source=meta["scores_sha256"],histories=hashes,
         macro=hashlib.sha256((out/"macro.tsv").read_bytes()).hexdigest(),
         note="Post hoc assay-level sensitivity. Tissue scores remain at selected and last only.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pilot","audit","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
