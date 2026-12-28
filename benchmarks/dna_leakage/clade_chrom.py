"""Audit assembly units and repeat the invertebrate development holdout."""
import argparse
from pathlib import Path

import numpy as np

from coding import kernel
from coding_qc import check
from compara import locus
from exact_roles import exact
from expression import SEEDS
from intervention import evaluate,verified
from zsv import integrity,save


def chromosome(key):
    species,assembly,chrom=key
    if species=="drosophila_melanogaster" and chrom in ("2L","2R","3L","3R"):
        chrom=chrom[0]
    return species,assembly,chrom


def run(source,results,out):
    base,records=verified(source)
    model,scores=verified(results)
    if base["scores_sha256"]!=model["source"]:
        raise ValueError("Source mismatch")
    lookup={r["gene"]:r for r in records}
    attempts={(r["kind"],int(r["panel"]),int(r["seed"])):r["status"] for r in scores if r["method"]=="chromosome"}
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for kind,j in sorted({k[:2] for k in attempts}):
        d=results/f"{kind}_{j}"
        with np.load(d/"truth.npz") as f:
            rec=[lookup[g] for g in f["gene"]]
            dev,y,gc,distal=[f[k] for k in ("dev","code","visible","gc3")]
        gram=kernel([r["aa"] for r in rec])
        unit=[locus(rec[i])[0] for i in dev]
        with np.load(d/"chromosome.npz") as f:
            np.testing.assert_array_equal(f["group"],unit)
        for tag,group in (("assembly_unit",unit),("chromosome",list(map(chromosome,unit)))):
            for seed in SEEDS:
                q=exact(group,seed)
                row=dict(kind=kind,panel=j,mode=tag,seed=seed,groups=len(set(group)),
                         unit_heuristic=attempts[kind,j,seed],feasible=int(q is not None))
                if q is None:
                    rows.append(row)
                    continue
                roles=np.full(len(rec),"zsv",dtype="U5")
                roles[dev]=q
                if len(set(zip(group,q)))!=len(set(group)):
                    raise ValueError("Broken groups")
                np.testing.assert_array_equal(roles=="zsv",[int(r["external"]) for r in rec])
                row.update(integrity({i:r["dna"] for i,r in enumerate(rec)},
                                     {i:r["family"] for i,r in enumerate(rec)},dict(enumerate(roles))))
                tr=np.flatnonzero(roles=="train")
                saved=dict(roles=roles,groups=group)
                for m,p,s in evaluate(gram,gc,y,distal,roles,tr):
                    saved[m]=p
                    if m=="aa_ridge":
                        row.update(check(y,p,distal,roles))
                        row.update(s)
                    elif m=="gc3_ols":
                        row.update(gc_z=s["zsv"],gc_g=s["gap"])
                np.savez_compressed(out/f"{kind}_{j}_{tag}_{seed}.npz",**saved)
                rows.append(row)
    rows.sort(key=len,reverse=True)
    save(out,rows,baseline=model["scores_sha256"],source=base["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","results","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
