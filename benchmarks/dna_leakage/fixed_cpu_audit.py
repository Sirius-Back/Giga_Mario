"""Audit transport of the BPNet-lite slot-zero replay across compute nodes."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np

from fixed_queries import INITIAL, ORDER, ROLES, expected_order, ordered
from intervention import verified
from profile_panel import sha
from quantitative_fit import BATCH, EPOCHS, MODES, select
from quantitative_replay import FILES, selection
from zsv import save

PREFLIGHT="aa2c8cfe9dc1a29010dee979d72e9f509fc773d02b52bf609c534c3dd232fec5"
ORIGINAL={
    ("mouse","family"):"47518b6d66d8f6ac815b32269e920df9600abbb591f3816e73fb08fa3ef65955",
    ("mouse","hf_w7_t25"):"cbfb46dbbe89982981b179425eb39c5478c8bf5129cb3b6bcf9a1e23cff38022",
    ("human","family"):"91248ed216f6a819ca70b2fa40dee1ef798a6ce62f9a2aceec24e7a8bca47e00",
    ("human","hf_w7_t25"):"84669275629d943734c65a43a294f96fa81e372185a896e9a045a84663c21d47",
}
METRICS=(*ROLES,"gap","test_gap","absolute_gap","absolute_test_gap","selection_skill")


def difference(x,y):
    if x.shape!=y.shape or x.dtype!=y.dtype or x.size==0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid prediction comparison")
    return float(np.max(np.abs(x.astype(float)-y.astype(float))))


def pair(old,new):
    result={}
    for k in METRICS:
        x,y=float(old[k]),float(new[k])
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("Undefined full-output metric")
        result["original_"+k]=x
        result["repeat_"+k]=y
        result["delta_"+k]=y-x
    for k in ("pass_skill",*(role+"_pass" for role in ROLES)):
        result["changed_"+k]=int(int(old[k])!=int(new[k]))
    return result


def files(path,record):
    for k,v in FILES.items():
        if sha(path/v)!=record[k]:
            raise ValueError("File digest changed")


def load(path,mode,initial):
    import torch
    with (path/"history.tsv").open() as f:
        graph,picks=selection(list(csv.DictReader(f,delimiter="\t")),select(mode),EPOCHS)
    state=torch.load(path/"states.pt",map_location="cpu",weights_only=True)
    spec=dict(seed=ORDER,train_order=expected_order(),arch="bpnet_lite",chosen=picks,
              mode=mode,batch=BATCH,epochs=EPOCHS)
    if initial is not None:
        spec["initial_seed"]=initial
    if any(state[k]!=v for k,v in spec.items()):
        raise ValueError("Unexpected settings or source selection")
    with np.load(path/"predictions.npz",allow_pickle=False) as archive:
        arrays={k:archive[k] for k in archive.files}
    digest=hashlib.sha256(b"".join(ordered(arrays["ids"][arrays[k]]) for k in ROLES)).hexdigest()
    keys={"ids",*ROLES}|{f"{k}_{s}" for k in picks for s in ("selected","last")}
    if arrays.keys()!=keys or len(picks)!=2*len(select(mode)):
        raise ValueError("Incomplete predictions")
    return graph,picks,arrays,digest


def compare(first,second,expected):
    a,p,x,d=first
    b,q,y,e=second
    if d!=expected or d!=e or p.keys()!=q.keys() or a.keys()!=b.keys():
        raise ValueError("Different role assignment or outputs")
    for k in ("ids",*ROLES):
        np.testing.assert_array_equal(x[k],y[k])
    for key in a:
        for role in ROLES:
            for field in ("_n","_null"):
                if a[key][role+field]!=b[key][role+field]:
                    raise ValueError("Inconsistent query count or baseline")
    for channel,endpoint in sorted({k[:2] for k in a}):
        name=channel+"_"+endpoint
        t=np.array([[float(a[channel,endpoint,j][r])-float(b[channel,endpoint,j][r])
                     for r in ROLES] for j in range(1,EPOCHS+1)])
        if not np.isfinite(t).all():
            raise ValueError("Incomplete trajectory")
        for stage in ("selected","last"):
            i,j=(p[name],q[name]) if stage=="selected" else (EPOCHS,EPOCHS)
            field=name+"_"+stage
            yield dict(channel=channel,endpoint=endpoint,stage=stage,original_epoch=i,repeat_epoch=j,
                       changed_epoch=int(i!=j),prediction_max=difference(x[field],y[field]),
                       first_train_abs=abs(t[0,0]),max_loss_at_equal_epoch=np.abs(t).max(),
                       **pair(a[channel,endpoint,i],b[channel,endpoint,j]))


def run(preflight,cells,repeat,out):
    if out.exists():
        raise FileExistsError(out)
    m,ledger=verified(preflight)
    meta,training=verified(repeat)
    if (m["scores_sha256"]!=PREFLIGHT or meta["preflight"]!=PREFLIGHT
            or meta["train_order"]!=expected_order() or len(training)!=24):
        raise ValueError("Wrong pilot receipts")
    idx={(x["source"],x["method"]):x["assignment"] for x in ledger if int(x["draw"])==0}
    folders={}
    for r in training:
        key=r["source"],r["method"]
        name=f'{r["source"]}_{r["method"]}_{r["start"]}_{r["mode"]}'
        if (int(r["draw"])!=0 or r["assignment"]!=idx[key] or name!=r["folder"]
                or int(r["start"]) not in INITIAL or r["mode"] not in MODES or name in folders):
            raise ValueError("Unknown or duplicate run")
        files(repeat/name,r)
        folders[name]=r
    results=[]
    for (sp,method),digest in ORIGINAL.items():
        origin=cells/f"{sp}_{method}_bpnet_lite"
        receipt,records=verified(origin)
        if receipt["scores_sha256"]!=digest or receipt["targets"]!=meta["targets"]:
            raise ValueError("Unexpected original experiment")
        for mode in MODES:
            tags={(r["history"],r["predictions"],r["state"],r["assignment"])
                  for r in records if r["mode"]==mode}
            (history,predictions,state,assignment),=tags
            if idx[sp,method]!=assignment:
                raise ValueError("Original assignment changed")
            files(origin/mode,dict(history=history,predictions=predictions,state=state))
            match=folders[f"{sp}_{method}_{ORDER}_{mode}"]
            first=load(origin/mode,mode,None)
            second=load(repeat/match["folder"],mode,ORDER)
            for summary in compare(first,second,assignment):
                results.append(dict(source=sp,method=method,mode=mode,
                                    identical_history=int(history==match["history"]),
                                    identical_archive=int(predictions==match["predictions"]),**summary))
    if len(results)!=256:
        raise ValueError("Incomplete set of comparisons")
    out.mkdir()
    save(out,results,preflight=PREFLIGHT,repeat=meta["scores_sha256"],
         note="Within each fixed model, signed changes are repeat minus original. No pooling across nodes.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("preflight","cells","repeat","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
