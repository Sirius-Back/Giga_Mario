"""Source-only stopping sensitivity for the primary quantitative filter contrast."""
import csv
from itertools import product

import numpy as np

from intervention import verified
from profile_panel import CHANNELS, sha
from quantitative_fit import EPOCHS, MODES, select
from quantitative_replay import ENDPOINTS, selection


def common_epoch(curves):
    """Equal weights for two filters by two supervision modes of a single endpoint."""
    x=np.asarray(curves,dtype=float)
    if x.shape!=(4,EPOCHS):
        raise ValueError("Need four complete quantitative curves")
    if np.isnan(x).all():
        return None
    if not np.isfinite(x).all() or (x<0).any():
        raise ValueError("Unequal source coverage or invalid losses")
    return int(np.argmin(x.mean(axis=0)))+1


def reconcile(index,picks,rows,mode,cols):
    """Check all loss fields shared with the replay and its two labelled epochs."""
    for col,e in product(cols,ENDPOINTS):
        c=CHANNELS[col]
        for stage,k in (("selected",picks.get(c+"_"+e)),("last",EPOCHS)):
            row=rows[c,e,stage,mode][0]
            if row["epoch"]!=("" if k is None else str(k)):
                raise ValueError("History and replay epochs differ")
            if k is not None:
                for key,value in index[c,e,k].items():
                    if key not in ("channel","endpoint") and value:
                        if not np.isclose(float(row[key]),float(value),atol=1e-10,rtol=0,equal_nan=True):
                            raise ValueError("History and replay metrics differ")


def histories(folder,rows,receipt):
    m,scores=verified(folder)
    if m["scores_sha256"]!=receipt["fit_scores"]:
        raise ValueError("Changed fit")
    result={}
    for mode in MODES:
        f=folder/mode/"history.tsv"
        if {r["history"] for r in scores if r["mode"]==mode}!={sha(f)}:
            raise ValueError("Changed training history")
        with f.open() as handle:
            trace=list(csv.DictReader(handle,delimiter="\t"))
        index,picks=selection(trace,select(mode),EPOCHS)
        reconcile(index,picks,rows,mode,select(mode))
        result[mode]=index
    return result


def shared_rows(index,curves,arch,filters):
    """Replace the selected scores with common-epoch history values for reporting."""
    for c,e in product(CHANNELS,ENDPOINTS):
        order=list(product(filters,(c.split("_")[0],"shared")))
        data=[curves[arch,arm][mode] for arm,mode in order]
        k=common_epoch([[h[c,e,i]["source_val"] for i in range(1,EPOCHS+1)] for h in data])
        for (arm,mode),h in zip(order,data):
            selected,_,denom=index[arch,arm][c,e,"selected",mode]
            if (k is None)!=(selected["available"]=="0"):
                raise ValueError("Unexpected common-epoch availability")
            row=dict(selected,stage="common")
            if k is not None:
                row.update(h[c,e,k])
            yield (arch,arm),(c,e,"common",mode),row,denom
