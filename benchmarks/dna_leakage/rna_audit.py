"""Replay RNA predictions, then remove relatives at fixed queries and training size."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from expression import arrays, assignment, evaluate, fit, gram
from intervention import matched_controls, verified
from zsv import save


def exposure(family,roles):
    train = np.flatnonzero(roles=="train")
    rel = train[np.isin(family[train],family[roles=="val"])]
    pool = train[~np.isin(family[train],family[roles!="train"])]
    return train,rel,pool


def audit(source,runs,out):
    meta,rows = verified(source)
    result = []
    hashes = []
    for path in runs:
        manifest,scores = verified(path)
        if manifest["source"]!=meta["scores_sha256"]:
            raise ValueError("Panel mismatch")
        hashes.append(manifest["scores_sha256"])
        blocks = defaultdict(dict)
        for r in scores:
            if r["status"]=="ok":
                key = r["crop"],int(r["panel"]),r["method"],int(r["start"])
                seed = int(r["seed"])
                if seed in blocks[key]:
                    raise ValueError("Repeated assignment")
                blocks[key][seed] = r
        for crop in (("promoter",) if "promoter" in rows[0] else ("dna","offset")):
            for j in range(5):
                rec,dna,aa,sp,family,dev,code,y,z = arrays(rows,crop,j)
                grams = gram(dna,aa)
                gc = np.array([(s.count("G")+s.count("C"))/len(s) for s in dna])
                wd = path/f"{crop}_{j}"
                with np.load(wd/"truth.npz") as f:
                    for k,v in dict(dev=dev,gene=[r["gene"] for r in rec],code=code,y=y,z=z).items():
                        np.testing.assert_array_equal(f[k],v)
                for (c,i,m,k),expected in blocks.items():
                    if (c,i)!=(crop,j):
                        continue
                    with np.load(wd/f"{m}_{k}.npz") as f:
                        data = {a:f[a] for a in f.files}
                    g = dict(enumerate(data["group"]))
                    group_families = defaultdict(set)
                    for a,b in g.items():
                        group_families[b].add(family[dev[a]])
                    mixed = np.mean([len(group_families[b])>1 for b in g.values()])
                    joined = 1-sum(len(v) for v in group_families.values())/len(dev)
                    if list(data["seed"])!=list(expected):
                        raise ValueError("Seed mismatch")
                    for idx,(s,old) in enumerate(expected.items()):
                        roles,info = assignment(g,s,dev,dna,family)
                        np.testing.assert_array_equal(roles,data["roles"][idx])
                        train,rel,pool = exposure(family,roles)
                        pred = fit(grams,sp,train,y,code)
                        for a,v in pred.items():
                            np.testing.assert_allclose(data[a][idx],v,atol=1e-10,rtol=0)
                        check = evaluate(roles,pred,y,z,code)
                        for a in ("val_kin","test_kin","zsv_kin","zsv_exact_rc"):
                            check[a] = info[a]
                        if any(abs(float(old[a])-v)>1e-10 for a,v in check.items()):
                            raise ValueError("Score mismatch")
                        pairs = matched_controls(rel,pool,sp,gc,np.random.default_rng([1450,j,s]))
                        clean = np.setdiff1d(train,pairs[:,0])
                        exposed = np.setdiff1d(train,pairs[:,1])
                        if (len(clean)!=len(exposed) or not np.array_equal(sp[pairs[:,0]],sp[pairs[:,1]])
                            or np.isin(family[clean],family[roles=="val"]).any()):
                            raise ValueError("Bad intervention")
                        row = dict(crop=c,panel=i,method=m,start=k,seed=s,removed=len(rel),
                                   size=len(clean),mixed=mixed,joined=2*joined,
                                   gc_diff=np.abs(gc[pairs[:,0]]-gc[pairs[:,1]]).mean() if len(rel) else 0)
                        masked = [fit(grams,sp,tr,y,code) for tr in (exposed,clean)] if len(rel) else [pred,pred]
                        for test,target in (("primary",y),("replica",z)):
                            changes = {}
                            for role in ("val","zsv"):
                                q = roles==role
                                a,b = [np.mean((p["ridge"][q]-target[q])**2) for p in masked]
                                changes[role] = b-a
                                row[test+"_"+role+"_benefit"] = b-a
                            row[test+"_delta"] = changes["val"]-changes["zsv"]
                        result.append(row)
                print(path.name,crop,j,len(result),flush=True)
    out.mkdir(parents=True,exist_ok=False)
    save(out,result,runs=hashes,source=meta["scores_sha256"],verified=len(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--runs",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    audit(**vars(p.parse_args()))
