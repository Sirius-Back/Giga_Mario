"""Replay one fixed-query BPNet-lite draw and decompose paired comparisons."""
import argparse
import csv
from itertools import product
from pathlib import Path
import socket

from fixed_cpu_audit import PREFLIGHT, files
from fixed_queries import ARMS, DRAWS, INITIAL, ORDER, ROLES, assignments, expected_order
from intervention import verified
from nt_transfer import table
from profile_panel import CHANNELS, sha
from quantitative_contrasts import METRICS, counts, effect, validate
from quantitative_fit import BATCH, EPOCHS, MODES, select
from quantitative_grid import locked, panel
from quantitative_replay import ENDPOINTS, check_scores, replay, selection
from quantitative_stopping import common_epoch
from zsv import save

FIT_COMMIT="2c60f8f310c559ac4dba719a9b9789ac0f8f1795"
STAGES=("selected","common","last")


def validated(index,channel,endpoint,epoch,denom):
    row=dict(index[channel,endpoint,epoch],available="1",stage="common")
    flags=validate(row,denom)
    result={k:float(row[k]) for k in METRICS}
    for role in ROLES:
        for field in ("","_null","_rho","_uniform"):
            raw=row.get(role+field)
            result[role+field]=float(raw) if raw else float("nan")
        result[role+"_n"]=int(row[role+"_n"])
        result[role+"_pass"]=int(row[role+"_pass"])
    return dict(result,**flags,available=1,epoch=epoch)


def quartet(curves):
    """Four complete 20-epoch curves ordered by mode, then filter."""
    if len(curves)!=4 or any(len(h)!=EPOCHS for h in curves):
        raise ValueError("Incomplete quartet")
    for h in curves:
        if [r["epoch"] for r in h]!=list(range(1,EPOCHS+1)):
            raise ValueError("Unordered epochs")
    # Keep the source averaging order identical to quantitative_stopping.shared_rows.
    shared=common_epoch([[r["source_val"] for r in curves[j]] for j in (0,2,1,3)])
    if shared is None:
        raise ValueError("Missing common checkpoint")
    picks=[min(h,key=lambda r:r["source_val"]) for h in curves]
    return {"selected":picks,"common":[h[shared-1] for h in curves],"last":[h[-1] for h in curves]}


def contrasts(group,assay):
    x,y,z,w=group
    filt=[effect([x,y]),effect([z,w])]
    modes=[effect([x,z]),effect([y,w])]
    interaction=effect(group)
    together=int(all(v["full_output_matched"] for v in filt+modes))
    for axis,conditions,values in (("filter",(assay,"shared"),filt),
                                   ("supervision",ARMS,modes),
                                   ("interaction",("single_minus_joint",),[interaction])):
        for label,d in zip(conditions,values):
            out=dict(axis=axis,condition=label,all_matched=together,**d)
            for k in METRICS:
                out["attenuation_"+k]=(abs(filt[0]["delta_"+k])-abs(filt[1]["delta_"+k])
                                       if axis=="interaction" else None)
            yield out


def reconstruct(path,tag,q,seq,targets,start,mode):
    import torch
    state=torch.load(path/"states.pt",map_location="cpu",weights_only=True)
    if state["initial_seed"]!=start:
        raise ValueError("Changed model start")
    scores=replay(path,seq,targets,q,mode,"bpnet_lite",ORDER)
    with (path/"history.tsv").open() as f:
        index,picks=selection(list(csv.DictReader(f,delimiter="\t")),select(mode),EPOCHS)
    if len(picks)!=2*len(select(mode)):
        raise ValueError("Missing source minimum")
    for r in scores:
        check_scores(index[r["channel"],r["endpoint"],r["epoch"]],{k:r[k] for k in METRICS})
    curves={}
    for col,endpoint in product(select(mode),ENDPOINTS):
        ch=CHANNELS[col]
        denom=counts(targets[2],q,ch,endpoint)
        h=[validated(index,ch,endpoint,k,denom) for k in range(1,EPOCHS+1)]
        for row in h:
            row.update(mode=mode,method=tag["method"],assignment=tag["assignment"],
                       unique_train=tag["unique_train"],val_kin=tag["val_kin"],
                       test_kin=tag["test_kin"],zsv_kin=tag["zsv_kin"])
        curves[ch,endpoint]=h
    return curves


def run(root,mapping,reference,targets,preflight,folder,draw,out):
    import torch
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cohort=locked(root,mapping,reference)
    entries=list(assignments(cohort))
    m,records=verified(preflight)
    meta,training=verified(folder)
    if (m["scores_sha256"]!=PREFLIGHT or meta["preflight"]!=PREFLIGHT or
            records!=[{k:str(v) for k,v in tag.items()} for tag,_ in entries]):
        raise ValueError("Changed preflight")
    outcomes,digest=panel(targets)
    required=dict(reference=cohort[-1],epochs=EPOCHS,batch=BATCH,batch_seed=ORDER,
                  initial=list(INITIAL),train_order=expected_order(),targets=digest,commit=FIT_COMMIT)
    if any(meta[k]!=v for k,v in required.items()):
        raise ValueError("Changed fit configuration")
    bank={r["folder"]:r for r in training}
    if not len(bank)==len(training)==24:
        raise ValueError("Repeated or incomplete fit ledger")
    seq=[r["dna"] for r in cohort[0]]
    curves={}
    for tag,q in entries:
        if tag["draw"]!=draw:
            continue
        sp,method=tag["source"],tag["method"]
        for start,mode in product(INITIAL,MODES):
            name=f"{sp}_{method}_{start}_{mode}"
            row=bank.pop(name)
            if any(row[k]!=str(v) for k,v in dict(tag,start=start,mode=mode).items()):
                raise ValueError("Unpaired fit receipt")
            files(folder/name,row)
            curves[sp,start,mode,method]=reconstruct(folder/name,tag,q,seq,outcomes,start,mode)
    if bank:
        raise ValueError("Unexpected draw")
    observed,results=[],[]
    for sp,start,ch,e in product(("human","mouse"),INITIAL,CHANNELS,ENDPOINTS):
        assay,tissue=ch.split("_")
        series=[curves[sp,start,mode,method][ch,e] for mode,method in product((assay,"shared"),ARMS)]
        for stage,group in quartet(series).items():
            labels=dict(draw=draw,source=sp,start=start,assay=assay,tissue=tissue,endpoint=e,stage=stage)
            observed.extend(dict(labels,**x) for x in group)
            results.extend(dict(labels,**d) for d in contrasts(group,assay))
    if len(observed)!=768 or len(results)!=960:
        raise ValueError("Incomplete audit grid")
    out.mkdir()
    table(out/"observed.tsv",observed)
    save(out,results,draw=draw,fit=meta["scores_sha256"],observed=sha(out/"observed.tsv"),
         preflight=PREFLIGHT,host=socket.gethostname(),torch=torch.__version__,
         note="One draw. Contrast order is 7/25 minus family and single minus shared. Interaction once.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","targets","preflight","folder","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--draw",type=int,choices=DRAWS,required=True)
    run(**vars(p.parse_args()))
