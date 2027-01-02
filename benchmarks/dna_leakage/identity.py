"""Audit pre-allocation co-clustering on the very same Compara development pairs."""
import argparse
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

from intervention import verified
from zsv import save

BINS = ("<30","30-50","50-70","70-90","90+")


def label(p):
    if not 0<=p<=100:
        raise ValueError("Invalid identity")
    return BINS[sum(p>=cut for cut in (30,50,70,90))]


def pairs(rows):
    by=defaultdict(list)
    for i,r in enumerate(rows):
        by[r["family"]].append(i)
    for family,indices in by.items():
        a,b=indices
        if rows[a]["min_identity"]!=rows[b]["min_identity"]:
            raise ValueError("Different identity on the same pair")
        yield family,a,b,label(float(rows[a]["min_identity"]))


def run(source,coding,out):
    out.mkdir(parents=True,exist_ok=False)
    m,rows=verified(source)
    c,results=verified(coding)
    if c["source_sha256"]!=m["scores_sha256"]:
        raise ValueError("Mismatched panels")
    lookup={r["gene"]:r for r in rows}
    records=[]
    for kind in ("ortholog","paralog"):
        for j in range(5):
            folder=coding/f"{kind}_{j}"
            methods={r["method"] for r in results if r["kind"]==kind and int(r["panel"])==j and r["status"]=="ok"}
            with np.load(folder/"truth.npz") as data:
                all_rows=[lookup[i] for i in data["gene"]]
            dev=[i for i,r in enumerate(all_rows) if not int(r["external"])]
            panel=[all_rows[i] for i in dev]
            groups={}
            for method in sorted(methods):
                with np.load(folder/f"{method}.npz") as f:
                    np.testing.assert_array_equal(dev,f["dev"])
                    groups[method]=f["group"]
            if "hf_w7_t25" not in groups:
                raise ValueError("Missing reference")
            for name,g in groups.items():
                sizes=Counter(g)
                merged={k for k,v in sizes.items() if v>2}
                for family,a,b,bin_id in pairs(panel):
                    linked=int(g[a]==g[b])
                    if not linked:
                        merged.update(k for k in (g[a],g[b]) if sizes[k]>1)
                for family,a,b,bin_id in pairs(panel):
                    records.append(dict(kind=kind,panel=j,method=name,identity_bin=bin_id,
                        linked=int(g[a]==g[b]),linked_ref=int(groups["hf_w7_t25"][a]==groups["hf_w7_t25"][b]),
                        cross_family_rows=int(g[a] in merged)+int(g[b] in merged)))
    save(out,records,source=m["scores_sha256"],coding=c["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","coding","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
