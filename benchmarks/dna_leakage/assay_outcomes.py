"""Prespecified K562 targets. The metadata audit precedes any fitting."""
import numpy as np

# Keys in the raw profile archive retain collection order.
PRIMARY={"chip":"chip_alt","atac":"atac"}
SECONDARY={"chip":"chip","atac":"atac_alt"}


def outcomes(task,rows,tracks):
    if task=="mpra":
        y=np.array([float(r["mpra"]) for r in rows])
        return {"primary":(y,None)}
    result={}
    for tag,group in (("primary",PRIMARY),("alternate",SECONDARY)):
        x=tracks[group[task]].astype(float)
        if not np.isfinite(x).all() or x.min()<0 or x.shape!=(len(rows),100):
            raise ValueError("Malformed enrichment profiles")
        # Use a shape target only where a normalized distribution exists.
        depth=x.sum(axis=1)
        prob=x/np.maximum(depth[:,None],1e-12)
        result[tag]=np.log1p(depth/100),prob
    return result
