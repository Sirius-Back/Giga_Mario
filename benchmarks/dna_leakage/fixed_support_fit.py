"""Fit only changed balanced allocations and replay every paired checkpoint."""
import argparse
from itertools import product
from pathlib import Path
import socket

from fixed_cpu_audit import files
from fixed_draw_audit import (ARMS, BATCH, CHANNELS, ENDPOINTS, EPOCHS, FIT_COMMIT, INITIAL, MODES,
                              ORDER, contrasts, expected_order, panel, quartet, reconstruct, table)
from fixed_eligibility import check_host, compute
from fixed_support import PREFLIGHT, design, locked, require, save, verified
from profile_panel import sha
from quantitative_fit import fit
from quantitative_replay import FILES

PANEL="c35bf756ac47bb9fb5f8794b18efb14cbf600d2bb6c8fafbe6d1c759a72c65b9"
TARGET="fc9819aa995ccd69dae06f176ddfa050d0a0bdeaabd177a709f2be4573b173e3"


def plan(cohort,preflight,support,draw):
    m,rows=verified(support)
    require(m["scores_sha256"]==PANEL and m["preflight"]==PREFLIGHT and
            all(sha(support/(f+".tsv"))==m[f] for f in ("pool","positions")),"Support digest mismatch")
    entries=list(design(cohort,preflight))
    require(rows==[{k:str(v) for k,v in tag.items()} for tag,*_ in entries],"Changed support")
    selected=[(dict(tag,unique_train=tag["after"]),q) for tag,q,*_ in entries if tag["draw"]==draw]
    require(len(selected)==4 and all(not tag["reuse"] for tag,q in selected if tag["method"]=="family"),
            "Unexpected control draw")
    return selected


def configurations(entries,previous):
    bank={r["folder"]:r for r in previous}
    require(len(bank)==len(previous)==24,"Missing original fits")
    for tag,q in entries:
        for start,mode in product(INITIAL,MODES):
            name=f'{tag["source"]}_{tag["method"]}_{start}_{mode}'
            r=bank.pop(name)
            old=dict(draw=tag["draw"],source=tag["source"],method=tag["method"],assignment=tag["prior"],
                     unique_train=tag["before"],start=start,mode=mode)
            require(all(r[k]==str(v) for k,v in old.items()),"Mismatched original")
            require(tag["reuse"]==int(r["assignment"]==tag["assignment"]),"Wrong reuse flag")
            yield dict(tag,folder=name,start=start,mode=mode),q,r
    require(not bank,"Unexpected original fit")


def effects(curves,entries,draw):
    observed,legacy=[],[]
    for sp,start,ch,e in product(("human","mouse"),INITIAL,CHANNELS,ENDPOINTS):
        assay,tissue=ch.split("_")
        four=[curves[sp,start,mode,arm][ch,e] for mode,arm in product((assay,"shared"),ARMS)]
        for stage,group in quartet(four).items():
            labels=dict(draw=draw,source=sp,start=start,assay=assay,tissue=tissue,endpoint=e,stage=stage)
            observed.extend(dict(labels,**x) for x in group)
            legacy.extend(dict(labels,**d) for d in contrasts(group,assay))
    def strings(row):
        return {k:str(v) for k,v in row.items()}
    ledger={(str(draw),t["source"],t["method"]):strings(t) for t,q in entries}
    comparisons=list(compute(list(map(strings,observed)),list(map(strings,legacy)),draw,ledger))
    return observed,comparisons


def run(root,mapping,reference,preflight,support,targets,original,draw,out):
    import torch
    check_host(socket.gethostname(),draw,False)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    cohort=locked(root,mapping,reference)
    entries=plan(cohort,preflight,support,draw)
    m,previous=verified(original)
    spec=dict(reference=cohort[-1],epochs=EPOCHS,batch=BATCH,batch_seed=ORDER,
              initial=list(INITIAL),train_order=expected_order(),targets=TARGET,
              preflight=PREFLIGHT,commit=FIT_COMMIT)
    require(all(m[k]==v for k,v in spec.items()),"Original run mismatch")
    jobs=list(configurations(entries,previous))
    for tag,q,r in jobs:
        if tag["reuse"]:
            files(original/tag["folder"],r)
    outcomes,digest=panel(targets)
    require(digest==TARGET,"Changed quantitative targets")
    seq=[r["dna"] for r in cohort[0]]
    out.mkdir()
    curves,records={},[]
    for tag,q,prior in jobs:
        mode,start=tag["mode"],tag["start"]
        path=(original if tag["reuse"] else out)/tag["folder"]
        print("reuse" if tag["reuse"] else "fit",tag["folder"],flush=True)
        if not tag["reuse"]:
            fit(seq,outcomes,q,mode,"bpnet_lite",ORDER,path,initial_seed=start)
        curves[tag["source"],start,mode,tag["method"]]=reconstruct(path,tag,q,seq,outcomes,start,mode)
        records.append(dict(tag,**{k:sha(path/v) for k,v in FILES.items()}))
    observed,comparisons=effects(curves,entries,draw)
    require(len(records)==24 and len(observed)==768 and len(comparisons)==960,"Incomplete draw")
    table(out/"fits.tsv",records)
    table(out/"observed.tsv",observed)
    save(out,comparisons,draw=draw,original=m["scores_sha256"],targets=digest,preflight=PREFLIGHT,
         support=PANEL,host=socket.gethostname(),fits=sha(out/"fits.tsv"),
         observed=sha(out/"observed.tsv"),train_order=expected_order(),initial=list(INITIAL),
         torch=str(torch.__version__),reused=sum(r["reuse"] for r in records))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","mapping","reference","preflight","support","targets","original","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--draw",type=int,choices=range(1,11),required=True)
    run(**vars(p.parse_args()))
