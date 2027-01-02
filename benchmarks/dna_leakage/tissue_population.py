"""Compare three validation populations against fixed external families."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from tissue_data import ASSAYS
from tissue_fit import inputs,select,scores
from tissue_groups import DIRECTIONS
from tissue_pool import COHORT,ARMS,kin
from tissue_regularize import choose
from tissue_select import path_predictions
from zsv import save

TESTS=("source_val","chrom","val")


def cohorts(rows,sp,g,train):
    q={k:g[k] for k in ("val","test","source_val","chrom","support","zsv")}
    q["train"]=np.array(train,dtype=int)
    avoid=set()
    for k in ("zsv","support","chrom","source_val","train","test","val"):
        ids=q[k]
        source=k in ("train","source_val","chrom")
        blocks={rows[i]["block"] for i in ids}
        if len(blocks)!=len(ids) or not len(ids) or blocks&avoid:
            raise ValueError("Membership")
        if any((rows[i]["species"]==sp)!=source for i in ids):
            raise ValueError("Direction")
        if source and any((rows[i]["chrom"]=="chr1")!=(k=="chrom") for i in ids):
            raise ValueError("Chromosome")
        if k!="train":
            avoid.update(blocks)
    return q


def evaluate(hist,y,q):
    for a in ASSAYS:
        c=select(a)
        i=choose(hist[:,:,c],q,y[:,c],"source_val")
        for stage,j in (("initial",0),("selected",i),("last",len(hist)-1)):
            rec,=scores(y,hist[j].astype(float),q,a)
            for k in TESTS:
                rec["gap_"+k]=rec["zsv"]-rec[k]
            yield dict(stage=stage,epoch=j+1,**rec)


def run(root,groups,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    panels=[inputs(root,j) for j in range(5)]
    if any(v[0]["scores_sha256"]!=COHORT for v in panels):
        raise ValueError("Feature mismatch")
    rows=sum((v[1] for v in panels),[])
    x,y=[np.concatenate([v[k] for v in panels]) for k in (2,3)]
    logs=[]
    allocation={}
    for sp in DIRECTIONS:
        meta,records=verified(groups/sp)
        if meta["cohort"]!=COHORT:
            raise ValueError("Wrong pool")
        with np.load(groups/sp/"pools.npz") as f:
            data=dict(f)
        for r in records:
            tr=data[r["method"]]
            if len(tr)!=int(r["available"]) or not set(tr)<=set(data["pool"]):
                raise ValueError("Capacity mismatch")
        if len(data["zsv"])!=300 or len(data["test"])!=425 or len(data["val"])!=425:
            raise ValueError("Target drift")
        allocation[sp]=data
    reduced=min(len(g["hf_w7_t25"]) for g in allocation.values())//25*25
    out.mkdir()
    results=[]
    for sp,g in allocation.items():
        for n in sorted({1500,reduced},reverse=True):
            for m in ARMS:
                tr=g[m][:n]
                state="ok" if len(tr)==n and n>0 else "short"
                if state=="ok" and (y[tr].std(0)==0).any():
                    state="constant"
                info=dict(source=sp,method=m,n=n,status=state)
                logs.append(info)
                if state!="ok":
                    continue
                q=cohorts(rows,sp,g,tr)
                counts={k+"_kin":kin(rows,q,tr,k) for k in ("val","test","zsv","support")}
                if counts["zsv_kin"] or counts["support_kin"] or (m=="family" and any(counts.values())):
                    raise ValueError("Forbidden relative")
                for seed in range(15520,15525):
                    hist=path_predictions(x,y,tr,"shared",seed)
                    selected={}
                    for rec in evaluate(hist,y,q):
                        k=rec["assay"]+"_"+rec["stage"]
                        p=hist[rec["epoch"]-1][:,select(rec["assay"])]
                        selected[k]=p
                        for role,idx in q.items():
                            ref=y[idx][:,select(rec["assay"])]
                            np.testing.assert_allclose(np.square(p[idx]-ref).mean(),rec[role],atol=1e-12,rtol=0)
                        results.append(dict(**info,seed=seed,**counts,**rec))
                    np.savez_compressed(out/f"{sp}_{n}_{m}_{seed}.npz",**selected)
                print(info,counts,flush=True)
    save(out,results,cohort=COHORT,attempts=logs,reduced=reduced,torch=torch.__version__)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","groups","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
