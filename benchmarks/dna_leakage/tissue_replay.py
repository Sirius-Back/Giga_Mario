"""Verify reciprocal membership, stored predictions, matching times and tissue errors."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from compara import keys
from intervention import verified
from tissue_data import ASSAYS,TISSUES
from tissue_fit import inputs,sets,MODES,EPOCHS
from tissue_groups import ARMS,DIRECTIONS
from tissue_small import N,groups,screen
from zsv import save


def require(x,msg):
    if not x:
        raise ValueError(msg)


def quarantine(rows):
    seen={}
    last={}
    paired=set()
    for r in sorted(rows,key=lambda t:int(t["start"])):
        b=r["block"]
        require((b,r["species"]) not in paired,"Repeated species")
        paired.add((b,r["species"]))
        require(r["role"]!="zsv" or r["past"]=="0","Old external block")
        state=(r["panel"],r["role"],r["mgi"])
        require(seen.setdefault(b,state)==state,"Reused or split component")
        c=r["species"],r["chrom"]
        x=int(r["start"])
        require(x-last.get(c,-1300)>=1300,"Neighbour across components")
        last[c]=x
        for word in keys(r["dna"]):
            require(seen.setdefault(("word",word),b)==b,"Shared canonical word")
        require(seen.setdefault(("family",r["family"]),b)==b,"Repeated graph component")
    require(len(paired)==8500 and Counter(r["species"] for r in rows)==dict(human=4250,mouse=4250)
            and len({r["block"] for r in rows})==4250,"Missing pair")


def stage_epoch(h,stage):
    require(len(h)==EPOCHS and np.isfinite(h).all(),"Invalid history")
    if stage=="fixed":
        return EPOCHS
    require(stage=="matched","Invalid checkpoint")
    idx=np.flatnonzero(h.max(axis=1)<=.01)
    return int(idx[0])+1 if len(idx) else None


def stats(y,p,q,r,adapt=False):
    a=ASSAYS.index(r["assay"])
    sel=slice(4*a,4*a+4)
    require(np.isfinite(p[:,sel]).all() and (p[:,sel]>=0).all() and
            (p[:,sel]<=1).all(),"Bad predictions")
    mu=y[q["train"],sel].mean(axis=0)
    out={}
    for k in (("val","test","zsv") if adapt else tuple(q)):
        t=y[q[k],sel]
        out[k]=np.mean(np.square(p[q[k],sel]-t),axis=0)
        out[k+"_null"]=np.mean(np.square(mu-t),axis=0)
        out[k+"_rate"]=t.mean(axis=0)
        for key in (k,k+"_null"):
            if key==k or not adapt:
                np.testing.assert_allclose(out[key].mean(),float(r[key]),rtol=0,atol=1e-12)
    np.testing.assert_allclose((out["zsv"]-out["val"]).mean(),float(r["gap"]),rtol=0,atol=1e-12)
    if adapt:
        for name,n in (("one",1),("all",4),("none",0)):
            ids=q["zsv"]
            sub=ids[y[ids,sel].sum(axis=1)==n]
            require(len(sub)==int(r[name+"_n"]),"Stratum")
            if len(sub):
                np.testing.assert_allclose(np.square(p[sub,sel]-y[sub,sel]).mean(),
                                           float(r[name]),atol=1e-12,rtol=0)
    return out


def run(root,out,alloc):
    base,allrows=verified(root/"panels")
    quarantine(allrows)
    summary=[]
    scopes={}
    models={}
    checksum={}
    plan=[]
    for j in range(5):
        _,rows,x,y=inputs(root,j)
        truth=np.array([[int(r[f"{a}_{t}"]) for a in ASSAYS for t in TISSUES] for r in rows])
        np.testing.assert_array_equal(y,truth)
        for arm in ARMS:
            g=groups(root,j,arm,base)
            path=root/f"groups/{j}/{arm}"
            _,attempts=verified(path)
            for r in attempts:
                sp=r["source"]
                plan.append(r)
                eligible={i for i,t in enumerate(rows) if t["role"] not in ("support","zsv")
                          and t["species"]==sp}
                forbid={g[i] for i,t in enumerate(rows) if t["role"] in ("val","test")
                        and t["species"]!=sp}
                keep={i for i in eligible if g[i] not in forbid}
                require(len(eligible)==595 and len(keep)==425-int(r["removed"])+int(r["available"])
                        and (len(keep)>=425)==(r["status"]=="ok"),"Capacity")
                k=DIRECTIONS.index(sp)
                small,tr=screen(rows,sp,g,15380+j*2+k)
                if len(tr)==N and (y[tr].std(0)>0).all():
                    d=root/"small"/f"{j}_{sp}_{arm}"
                    np.testing.assert_array_equal(np.load(d/"indices.npy"),tr)
                    scopes["small",arm,j,sp]=(sets(rows,sp,tr),y,d)
                if r["status"]!="ok":
                    continue
                with np.load(path/"training.npz") as f:
                    train=f[sp]
                require(len(train)==425 and set(train)<=keep,"Invalid training pool")
                q=sets(rows,sp,train)
                kin={rows[i]["block"] for i in train}
                for label in ("val","test"):
                    hits=sum(rows[i]["block"] in kin for i in q[label])
                    require(hits==int(r[label+"_kin"]),"Kin count")
                scopes[arm,arm,j,sp]=(q,y,None)
    required=set()
    for (run,arm,j,sp),(q,y,d) in scopes.items():
        for mode in (("shared",) if run=="small" else MODES):
            path=d or root/arm/f"{j}_{sp}_{mode}"
            h=np.load(path/"history.npy")
            for stage in ("fixed","matched"):
                epoch=stage_epoch(h,stage)
                if epoch is None:
                    continue
                key=(run,arm,j,sp,mode,stage)
                models[key]=(epoch,h[epoch-1].max(),np.load(path/(stage+".npy")))
                for a in ASSAYS:
                    if mode in (a,"shared"):
                        required.add(key+(a,))
    for run in (*ARMS,"small"):
        path=root/run
        if not (path/"manifest.json").exists():
            require(json.loads((path/"unavailable.json").read_text())==
                    [r for r in plan if r["method"]==run],"Missing failure record")
            continue
        meta,results=verified(path)
        require(meta["cohort"]==base["scores_sha256"],"Membership")
        checksum[run]=meta["scores_sha256"]
        for r in results:
            arm,j,sp,mode,stage=r["method"],int(r["panel"]),r["source"],r["mode"],r["stage"]
            key=(run,arm,j,sp,mode,stage)
            required.remove(key+(r["assay"],))
            epoch,ratio,p=models[key]
            require(int(r["epoch"])==epoch and np.isclose(ratio,float(r["max_train_ratio"])),"Matching time")
            q,y,_=scopes[run,arm,j,sp]
            v=stats(y,p,q,r)
            for i,t in enumerate(TISSUES):
                summary.append(dict(run=run,method=arm,panel=j,source=sp,mode=mode,stage=stage,
                                    assay=r["assay"],tissue=t,**{k:z[i] for k,z in v.items()}))
    require(not required,"Missing score")
    am,adapt=verified(root/"adaptation")
    checksum["adaptation"]=am["scores_sha256"]
    combos=set()
    for r in adapt:
        arm,j,sp=r["method"],int(r["panel"]),r["source"]
        q,y,_=scopes[arm,arm,j,sp]
        name=f"{r['mode']}_{r['n']}"
        combos.add((arm,j,sp,name,r["assay"]))
        with np.load(root/"adaptation"/f"{arm}_{j}_{sp}.npz") as f:
            np.testing.assert_array_equal(f["support"],np.random.default_rng([1533,j]).permutation(q["support"]))
            np.testing.assert_array_equal(f["frozen_0"],models[arm,arm,j,sp,"shared","fixed"][2])
            stats(y,f[name],q,r,True)
    require(len(combos)==len(adapt)==280,"Support coverage")
    alloc.mkdir()
    save(alloc,plan,cohort=base["scores_sha256"])
    out.mkdir()
    save(out,summary,models=checksum,cohort=base["scores_sha256"],adapted_rows=len(adapt),
         checkpoints=len(models))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out","alloc"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
