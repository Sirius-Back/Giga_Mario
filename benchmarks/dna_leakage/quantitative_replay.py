"""Reconstruct selected and final quantitative outputs from saved model weights."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

import quantitative_grid as grid
from external_fit import ROLES
from intervention import verified
from profile_panel import CHANNELS, sha
from quantitative_fit import ARCHS, BATCH, BP, EPOCHS, MODES, build, infer, inputs, membership, prepare, select
from quantitative_metrics import score, select_epoch
from zsv import save, source_revision


ENDPOINTS=("level","shape")
FILES={"history":"history.tsv","predictions":"predictions.npz","state":"states.pt"}
SUMMARY=("val","test","zsv","gap","absolute_gap","test_gap","selection_skill","pass_skill")


def order_digest(seed,n,epochs):
    rng=np.random.default_rng([seed,1548])
    h=hashlib.sha256()
    for _ in range(epochs):
        h.update(rng.permutation(n).astype("<i8").tobytes())
    return h.hexdigest()


def selection(trace,cols,epochs):
    index={(r["channel"],r["endpoint"],int(r["epoch"])):r for r in trace}
    expected={(CHANNELS[c],e,k) for c in cols for e in ENDPOINTS for k in range(1,epochs+1)}
    if set(index)!=expected or len(trace)!=len(index):
        raise ValueError("Incomplete or duplicated history")
    picks={}
    for c in cols:
        channel=CHANNELS[c]
        for e in ENDPOINTS:
            epoch=select_epoch([index[channel,e,k]["source_val"] for k in range(1,epochs+1)])
            if epoch is not None:
                picks[channel+"_"+e]=epoch
    return index,picks


def check_scores(record,expected):
    for k,v in expected.items():
        if isinstance(v,str):
            if record[k]!=v:
                raise ValueError("Changed "+k)
        elif not np.isclose(float(record[k]),v,rtol=0,atol=1e-10,equal_nan=True):
            raise ValueError("Changed "+k)


def replay(folder,seq,targets,q,mode,arch,seed,*,epochs=EPOCHS,batch=BATCH):
    import torch
    ids,local=membership(q,len(seq))
    cols=select(mode)
    with (folder/"history.tsv").open() as f:
        index,picks=selection(list(csv.DictReader(f,delimiter="\t")),cols,epochs)
    state=torch.load(folder/"states.pt",map_location="cpu",weights_only=True)
    spec=dict(seed=seed,mode=mode,arch=arch,chosen=picks,epochs=epochs,batch=batch,
              train_order=order_digest(seed,len(q["train"]),epochs))
    if any(state[k]!=v for k,v in spec.items()) or set(state["states"])!=set(picks.values())|{epochs}:
        raise ValueError("Inconsistent training or checkpoint selection")
    level,profile,n=(x[ids][:,cols] for x in targets)
    tr=local["train"]
    x,x_mu,x_sd=inputs([seq[i] for i in ids],tr,arch)
    center,scale,coverage=prepare(level,n,tr)
    for k,v in dict(x_mu=x_mu,x_sd=x_sd,center=center,scale=scale,coverage=coverage).items():
        np.testing.assert_array_equal(state[k].numpy(),v)
    model=build(arch)
    if sum(p.numel() for p in model.parameters())!=state["parameters"]:
        raise ValueError("Parameter count changed")
    x=torch.from_numpy(x)
    forecasts={}
    for epoch,weights in state["states"].items():
        model.load_state_dict(weights,strict=True)
        forecasts[epoch]=infer(model,x,cols,center,scale)
    results=[]
    with np.load(folder/"predictions.npz",allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"],ids)
        for k in ROLES:
            np.testing.assert_array_equal(data[k],local[k])
        names={"ids",*ROLES}
        for j,c in enumerate(cols):
            channel=CHANNELS[c]
            for stage in ("selected","last"):
                pair=[]
                for i,e in enumerate(ENDPOINTS):
                    key=channel+"_"+e
                    k=picks.get(key) if stage=="selected" else epochs
                    rec=dict(mode=mode,channel=channel,endpoint=e,stage=stage,
                             available=int(k is not None),epoch=k)
                    # A missing source shape has no forecast. An available level
                    # still needs a shape array for the joint scorer below.
                    if k is None:
                        if e!="shape" or n[local["source_val"],j].any():
                            raise ValueError("Unexplained missing selection")
                        results.append(dict(rec,pass_skill=0))
                        pair.append(np.full((len(ids),60),1/60.))
                        continue
                    name=key+"_"+stage
                    names.add(name)
                    pred=data[name]
                    np.testing.assert_allclose(pred,forecasts[k][i][:,j],rtol=1e-5,atol=1e-6)
                    pair.append(pred)
                calculated=score(level[:,j],profile[:,j],n[:,j],*pair,local)
                for e,stats in zip(ENDPOINTS,calculated):
                    key=channel+"_"+e
                    k=picks.get(key) if stage=="selected" else epochs
                    if k is None:
                        continue
                    check_scores(index[channel,e,k],stats)
                    results.append(dict(mode=mode,channel=channel,endpoint=e,stage=stage,
                                        available=1,epoch=k,**stats))
        if set(data.files)!=names:
            raise ValueError("Unexpected or missing forecasts")
    return results


def validate_summary(rows,records,tag,files):
    grouped={}
    selected=set()
    for r in records:
        if not r["available"]:
            continue
        key=(r["channel"],r["endpoint"])
        if r["stage"]=="selected":
            selected.add(key)
        epochs=grouped.setdefault((*key,r["epoch"]),{})
        epochs[r["stage"]]=r
    if len(grouped)!=len(rows):
        raise ValueError("Wrong number of checkpoint scores")
    for row in rows:
        key=(row["channel"],row["endpoint"],int(row["epoch"]))
        stages=grouped.pop(key,None)
        if not stages:
            raise ValueError("Duplicate or unknown checkpoint score")
        r=next(iter(stages.values()))
        check_scores(row,dict(**tag,mode=r["mode"],selected=int("selected" in stages),
                              last=int("last" in stages),selected_available=int(key[:2] in selected),
                              **files,**{k:r[k] for k in SUMMARY}))


def replay_tag(tag,train):
    """Keep assignment multiplicity separate from per-output coverage."""
    if tag["train_n"]!=len(train) or tag["unique_train"]!=len(set(train)):
        raise ValueError("Changed training multiplicity")
    result=tag.copy()
    result["assigned_train_n"]=result.pop("train_n")
    return result


def run(root,mapping,reference,targets,cell,out):
    import torch
    source_revision()
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,rows=verified(cell)
    arch=meta["arch"]
    if arch not in ARCHS or {r["mode"] for r in rows}!=set(MODES):
        raise ValueError("Incomplete model set")
    cohort=grid.locked(root,mapping,reference)
    first=rows[0]
    (tag,q),=[(t,v) for t,v in grid.plan(cohort,int(first["slot"]))
              if t["source"]==first["source"] and t["method"]==first["method"]]
    allocation=replay_tag(tag,q["train"])
    outcomes,digest=grid.panel(targets)
    expected=dict(preflight=False,cohort=grid.COHORT,external=grid.EXTERNAL,graph=grid.GROUPS,
                  assignment_source=cohort[-1],targets=digest,arch=arch,epochs=EPOCHS,batch=BATCH,
                  bpnet=BP if arch=="bpnet_lite" else None,torch=torch.__version__,
                  optimizer="AdamW 0.001, wd=0.01",order_sha=order_digest(tag["seed"],len(q["train"]),EPOCHS))
    if any(meta[k]!=v for k,v in expected.items()):
        raise ValueError("Changed training environment, reference or inputs")
    seq=[r["dna"] for r in cohort[0]]
    records=[]
    for mode in MODES:
        folder=cell/mode
        saved=[r for r in rows if r["mode"]==mode]
        files={k:sha(folder/name) for k,name in FILES.items()}
        for row in saved:
            check_scores(row,dict(**tag,**files))
        results=replay(folder,seq,outcomes,q,mode,arch,tag["seed"])
        validate_summary(saved,results,tag,files)
        records.extend(dict(**allocation,arch=arch,**r) for r in results)
    if len(records)!=64:
        raise ValueError("Incomplete quantitative replay")
    keys=list(dict.fromkeys(k for r in records for k in r))
    out.mkdir()
    save(out,[{k:r.get(k) for k in keys} for r in records],**expected,
         fit_commit=meta["commit"],fit_scores=meta["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","mapping","reference","targets","cell","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
