"""Verify same-node replay and quantify cross-node drift by stopping rule."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from intervention import verified
from zsv import save

KEY=("source","method","model","network","assay","stage")
ROLES=("train","source_val","val","test","zsv")


def index(rows):
    by={tuple(r[k] for k in KEY):r for r in rows}
    if not rows or len(by)!=len(rows):
        raise ValueError("Missing or repeated result")
    return by


def compare(main,repeat,expect_subset=False):
    a,b=index(main),index(repeat)
    if not (a.keys()<=b.keys() if expect_subset else a.keys()==b.keys()):
        raise ValueError("Outcomes or protocols do not match")
    for k,r in a.items():
        s=b[k]
        if any(s[f]!=r[f] for role in ROLES for f in (role+"_rate",role+"_null")):
            raise ValueError("Targets differ")
        changes={field:abs(float(s[field])-float(r[field])) for field in ("zsv","val","test","gap","test_gap")}
        if not np.isfinite(list(changes.values())).all():
            raise ValueError("Nonfinite difference")
        yield dict(model=r["model"],stage=r["stage"],same=int(r==s),
                   gates=int(s["pass_skill"]!=r["pass_skill"]),picks=int(s["epoch"]!=r["epoch"]),**changes)


def validate_ids(a,b,main):
    folders={"_".join(k[:4]) for k in index(main)}
    for folder in sorted(folders):
        with np.load(a/folder/"predictions.npz") as f,np.load(b/folder/"predictions.npz") as g:
            for field in ("ids",*ROLES):
                np.testing.assert_array_equal(f[field],g[field])
            np.testing.assert_array_equal(f["history"][:,:2],g["history"][:,:2])
    return len(folders)


def run(original,laplas,griffin,again,out):
    inputs={}
    digests={}
    for path in (original,laplas,griffin,again):
        meta,rows=verified(path)
        key=(meta["external"],meta["cohort"],meta["allocation"])
        if inputs and key!=common:
            raise ValueError("Mismatched panels")
        common=key
        if path!=original:
            if len(rows)!=880 or meta["random_ph"]!=verified(laplas)[0]["random_ph"]:
                raise ValueError("Different encoder draws")
        elif len(rows)!=560:
            raise ValueError("Incomplete original panel")
        inputs[path]=rows
        digests[str(path)]=meta["scores_sha256"]
    result=[]
    checks={}
    for name,p,q in [("laplas_repeat",original,laplas),("griffin_repeat",griffin,again),
                     ("cross_node",laplas,griffin)]:
        checks[name]=validate_ids(p,q,inputs[p])
        groups=defaultdict(list)
        for r in compare(inputs[p],inputs[q],p==original):
            groups[r["stage"],r["model"]].append(r)
            groups[r["stage"],"all"].append(r)
        for (stage,model),g in groups.items():
            summary={k:sum(r[k] for r in g) for k in ("same","gates","picks")}
            for k in ("zsv","gap","test","val","test_gap"):
                v=[r[k] for r in g]
                summary[k+"_median"]=float(np.median(v))
                summary[k+"_max"]=max(v)
            result.append(dict(comparison=name,stage=stage,model=model,n=len(g),**summary))
    out.mkdir()
    save(out,result,checks=checks,digests=digests,
         note="Within-node checks use exact formatted score rows. Absolute differences compare identical role order, head starts and target prevalence.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("original","laplas","griffin","again","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
