"""Check exact feasibility and repeat at a compatible nested panel size."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from clade import validate
from intervention import verified
from quota_check import feasible
from zsv import save


def nested(q):
    picked=[]
    for ext,n in [(0,32),(1,8)]:
        ids=list(dict.fromkeys(r["family"] for r in q if int(r["external"])==ext))
        if len(ids)!=n*9//8:
            raise ValueError("Unexpected history")
        picked.extend(r for r in q if r["family"] in ids[:n])
    if len(picked)!=80 or not feasible([2]*32) or feasible([2]*36):
        raise ValueError("Unexpected family capacity")
    return picked


def run(source,results,out):
    base,records=verified(source)
    model,scores=verified(results)
    if base["scores_sha256"]!=model["source"]:
        raise ValueError("Source mismatch")
    audit={}
    for kind,j,q in validate(records):
        for method in set(r["method"] for r in scores if r["kind"]==kind and r["panel"]==str(j)
                          and r["status"]!="ok"):
            with np.load(results/f"{kind}_{j}"/(method+".npz")) as f:
                labels=list(map(str,f["group"]))
            audit[f"{kind}_{j}_{method}"]=feasible(list(Counter(labels).values()))
    selected=[r for kind,j,q in validate(records) if kind=="paralog" for r in nested(q)]
    list(validate(selected))
    out.mkdir()
    save(out,selected,source=base["scores_sha256"],results=model["scores_sha256"],
         feasible_by_failed_grouping=audit,per_panel=40)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","results","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
