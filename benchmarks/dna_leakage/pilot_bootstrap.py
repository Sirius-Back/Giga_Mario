"""Paired target-group bootstrap conditional on the fitted 440-update pilots."""
import argparse
from pathlib import Path
import hashlib

import numpy as np

from intervention import verified
from refit_ledger import require
from zsv import save

LABELS="c79a395a7dfd50151e644ac760f2f63e1640fbee4423aefe6da6d1a7e070f553"
ROLES=("val","test","zsv")
TISSUES=("stomach","lung","kidney","liver")
KEYS=("arch","origin","tune","assay","mode","method","stage")
AXES={"arch":("nt","ph"),"origin":("random","pretrained"),"tune":("0","1"),
      "method":("hf_w7_t25","family"),"mode":("single","shared")}
SEED=169400
REPEATS=5000


def bootstrap(losses,seed=SEED,repeats=REPEATS):
    """Use one occurrence per group per role before resampling. First row is observed."""
    out={}
    for i,role in enumerate(ROLES):
        x=np.asarray(losses[role],dtype=float)
        require(x.ndim==2 and len(x)>1 and np.isfinite(x).all() and x.min()>=0 and x.max()<=1,
                "Invalid squared errors")
        n=len(x)
        rng=np.random.default_rng([seed,i])
        counts=rng.multinomial(n,np.full(n,1/n),size=repeats)
        out[role]=np.vstack([x.mean(axis=0),counts@x/n])
    for role,field in (("val","gap"),("test","test_gap")):
        out[field]=out["zsv"]-out[role]
        out["absolute_"+field]=abs(out[field])
    return out


def evaluate(boot,keys):
    index={k:i for i,k in enumerate(keys)}
    require(len(index)==len(keys),"Repeated comparison unit")
    for key,i in index.items():
        for axis,(left,right) in AXES.items():
            pos=KEYS.index(axis)
            if key[pos]!=left:
                continue
            j=index[key[:pos]+(right,)+key[pos+1:]]
            record=dict(zip(KEYS,key),axis=axis,alternative=right)
            joint=np.ones(len(boot["zsv"]),dtype=bool)
            for name,z in boot.items():
                delta=z[:,i]-z[:,j]
                lo,hi=np.quantile(delta[1:],[.025,.975])
                record[name]=delta[0]
                record[name+"_low"]=lo
                record[name+"_high"]=hi
                if name in ("zsv","absolute_gap","absolute_test_gap"):
                    joint &= delta>0
            yield dict(record,all_three=int(joint[0]),joint_fraction=joint[1:].mean())


def collect(root,arch,sp,labels,roster):
    path=root/("transfer_"+sp)
    top,rows=verified(path)
    require(top["source"]==sp and top["batch"]==25 and top["epochs"]==20 and top["head_seed"]==15520
            and len(rows)==64 and ("model.safetensors" in top["encoder"])==(arch=="nt"),
            "Unexpected encoder grid")
    values={}
    hashes={}
    for r in rows:
        mode=r["mode"]
        require(r["source"]==sp and r["slot"]=="0" and r["zsv_kin"]=="0" and mode in (r["assay"],"shared")
                and r["stage"] in ("selected","last") and r["assay"] in ("atac","ctcf"),"Invalid pilot")
        item=dict(r,arch=arch,mode="shared" if mode=="shared" else "single")
        require(all(item[k] in opts for k,opts in AXES.items()),"Unknown comparison arm")
        key=tuple(item[k] for k in KEYS)
        require(key not in values,"Repeated score")
        name="_".join(r[k] for k in ("origin","method","mode","tune"))
        fit=path/name
        m,scores=verified(fit)
        f=fit/"predictions.npz"
        require(r in scores and m["updates"]==440 and m["encoder"]==top["encoder"],"Unpaired prediction")
        if name not in hashes:
            hashes[name]=hashlib.sha256(f.read_bytes()).hexdigest()
        require(m["files"]["predictions.npz"]==hashes[name],"Corrupt probabilities")
        with np.load(f,allow_pickle=False) as pack:
            ids=pack["ids"]
            p=pack[r["assay"]+"_"+r["stage"]]
            require(p.shape==(len(ids),4) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,
                    "Invalid probabilities")
            q={k:ids[pack[k]] for k in ("train","source_val",*ROLES)}
            fingerprint=hashlib.sha256(b"".join(v.astype("<i8").tobytes() for v in q.values())).hexdigest()
            require(fingerprint==r["assignment"] and len(np.unique(ids))==len(ids)
                    and np.array_equal(np.sort(np.concatenate(list(q.values()))),ids),"Unverified roster")
            for role,indices in q.items():
                label=(role,r["method"] if role=="train" else "all")
                np.testing.assert_array_equal(roster.setdefault(label,indices),indices)
            errors={}
            for role in ROLES:
                ix=q[role]
                require(len(ix)==(425 if role!="zsv" else 271 if sp=="mouse" else 293)
                        and {int(i) for i in ix}==labels[role].keys(),"Different target groups")
                y=np.array([[int(labels[role][int(i)][r["assay"]+"_"+t]) for t in TISSUES] for i in ix])
                loss=np.square(p[pack[role]]-y).mean(axis=1)
                require(abs(loss.mean()-float(r[role]))<1e-10,"Stored Brier mismatch")
                errors[role]=loss
            values[key]=errors
    require(len(hashes)==24,"Missing models")
    return values,top["scores_sha256"],hashes


def run(nt,ph,composition,source,out):
    info,targets=verified(composition)
    require(info["scores_sha256"]==LABELS,"Changed evaluation cohort")
    labels={k:{int(r["index"]):r for r in targets if r["source"]==source and r["role"]==k} for k in ROLES}
    roster={}
    values={}
    inputs={}
    hashes={}
    for arch,root in (("nt",nt),("ph",ph)):
        panel,inputs[arch],hashes[arch]=collect(root,arch,source,labels,roster)
        values.update(panel)
    keys=sorted(values)
    seed=SEED+int(source=="human")
    losses={role:np.column_stack([values[k][role] for k in keys]) for role in ROLES}
    results=[dict(r,source=source) for r in evaluate(bootstrap(losses,seed),keys)]
    require(len(keys)==128 and len(results)==320,"Incomplete comparison grid")
    out.mkdir()
    save(out,results,inputs=inputs,predictions=hashes,composition=LABELS,repeats=REPEATS,seed=seed,
         note="Paired target groups only. Intervals are pointwise and conditional on fixed fitted models.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("nt","ph","composition","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--source",choices=("mouse","human"),required=True)
    run(**vars(p.parse_args()))
