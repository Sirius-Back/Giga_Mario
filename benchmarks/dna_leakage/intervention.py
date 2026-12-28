"""Check stored splits and compare train deletions on fixed queries."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from coding import kernel,predict
from controls import macro_f1
from zsv import save,integrity,metrics


def matched_controls(removed,pool,species,gc,rng):
    from scipy.optimize import linear_sum_assignment
    match=[]
    for sp in sorted(set(species[removed])):
        a=removed[species[removed]==sp]
        b=pool[species[pool]==sp]
        if len(a)>len(b):
            raise ValueError(f"Insufficient unexposed controls for {sp}")
        # Match to the same species with minimum total GC3 distance.
        cost=np.abs(gc[a,None]-gc[None,b])
        i,j=linear_sum_assignment(cost+rng.uniform(0,1e-8,cost.shape))
        match.extend((a[x],b[y]) for x,y in zip(i,j))
    return np.array(sorted(match),dtype=int).reshape(-1,2)


def evaluate(g,gc,y,distal,roles,tr):
    for name,task,pred in predict(g,gc,y,distal,tr):
        scores={}
        for role in ("train","val","test","zsv"):
            q=tr if role=="train" else np.flatnonzero(roles==role)
            if task=="family_code":
                scores[role]=macro_f1(y[q],pred[q],2)
            else:
                scores[role]=np.mean((distal[q]-pred[q])**2)
        yield name,pred,metrics(**scores,loss=task!="family_code")


def verified(path):
    meta=json.loads((path/"manifest.json").read_text())
    f=path/"scores.tsv"
    if meta["scores_sha256"]!=hashlib.sha256(f.read_bytes()).hexdigest():
        raise ValueError("Invalid input scores")
    with f.open() as handle:
        return meta,list(csv.DictReader(handle,delimiter="\t"))


def run(source,coding,out):
    out.mkdir(parents=True,exist_ok=False)
    m,rows=verified(source)
    c,results=verified(coding)
    if c["source_sha256"]!=m["scores_sha256"]:
        raise ValueError("Panel mismatch")
    ids={r["gene"]:r for r in rows}
    if len(ids)!=len(rows):
        raise ValueError("Gene reused")
    output=[]
    checked=0
    for kind in ("ortholog","paralog"):
        for j in range(5):
            folder=coding/f"{kind}_{j}"
            sub=[r for r in results if r["kind"]==kind and int(r["panel"])==j and r["status"]=="ok"]
            with np.load(folder/"truth.npz") as data:
                rec=[ids[i] for i in data["gene"]]
                gc,distal,y=(data[k] for k in ("visible","gc3","code"))
            if {r["gene"] for r in rec}!={r["gene"] for r in rows if r["kind"]==kind and int(r["panel"])==j}:
                raise ValueError("Panel ID drift")
            np.testing.assert_array_equal(distal,[float(r["gc3"]) for r in rec])
            np.testing.assert_array_equal(gc,[sum(b in "GC" for b in r["dna"][2::3])/100 for r in rec])
            g=kernel([r["aa"] for r in rec])
            species=np.array([r["species"] for r in rec])
            families=np.array([r["family"] for r in rec])
            for method in sorted({r["method"] for r in sub}):
                expected={r["model"]:r for r in sub if r["method"]==method}
                with np.load(folder/f"{method}.npz") as f:
                    roles=f["roles"]
                    np.testing.assert_array_equal(roles=="zsv",[int(r["external"]) for r in rec])
                    info=integrity({k:r["dna"] for k,r in enumerate(rec)},dict(enumerate(families)),
                                   dict(enumerate(roles)))
                    if len(set(f["group"]))!=len(set(zip(f["group"],roles[f["dev"]]))):
                        raise ValueError("Broken group")
                    tr=np.flatnonzero(roles=="train")
                    for name,pred,stats in evaluate(g,gc,y,distal,roles,tr):
                        np.testing.assert_allclose(f[name],pred,rtol=0,atol=1e-10)
                        for k,v in (stats|info).items():
                            np.testing.assert_allclose(v,float(expected[name][k]),rtol=0,atol=1e-10)
                        checked+=1
                val=roles=="val"
                relatives=tr[np.isin(families[tr],families[val])]
                pool=tr[~np.isin(families[tr],families[roles!="train"])]
                if len(relatives)!=info["val_kin"]:
                    raise ValueError("Pair count")
                clean=np.setdiff1d(tr,relatives)
                baseline={k:v for k,_,v in evaluate(g,gc,y,distal,roles,clean)}
                for repeat in range(3 if len(relatives) else 1):
                    rng=np.random.default_rng([1434,j,repeat])
                    matches=matched_controls(relatives,pool,species,gc,rng)
                    exposed=np.setdiff1d(tr,matches[:,1])
                    if len(clean)!=len(exposed) or np.any(np.isin(families[clean],families[val])):
                        raise ValueError("Unmatched train size or residual validation kin")
                    np.save(out/f"{kind}_{j}_{method}_{repeat}.npy",matches)
                    error=np.abs(gc[matches[:,0]]-gc[matches[:,1]])
                    for name,_,stats in evaluate(g,gc,y,distal,roles,exposed):
                        ref=baseline[name]
                        output.append(dict(kind=kind,panel=j,method=method,model=name,repeat=repeat,
                           n_fit=len(clean),removed=len(relatives),gc3_difference=error.mean() if len(error) else 0.,
                           val_exposed=stats["val"],val_clean=ref["val"],zsv_exposed=stats["zsv"],zsv_clean=ref["zsv"],
                           gap_exposed=stats["gap"],gap_clean=ref["gap"],delta_gap=stats["gap"]-ref["gap"]))
            print(kind,j,checked,flush=True)
    if checked!=sum(r["status"]=="ok" for r in results):
        raise ValueError("Incomplete readback")
    save(out,output,verified=checked,coding=c["scores_sha256"],seed=1434)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","coding","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
