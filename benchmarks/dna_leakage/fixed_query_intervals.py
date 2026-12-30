"""Paired query uncertainty for both starting states on the reference allocation."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from fixed_queries import INITIAL, assignments
from intervention import verified
from profile_panel import CHANNELS, sha
from quantitative_contrasts import STAGES, same
from quantitative_fit import membership
from quantitative_grid import SOURCES, locked, panel
from quantitative_metrics import EVALUATION
from quantitative_replay import ENDPOINTS
from quantitative_skill import ARMS, DRAWS, SEED, append, contrast, role_estimates, weights
from refit_ledger import require
from rotation_profile_effects import PRIMARY
from zsv import save

FIT="936ed45618d234b6c72574496760fed31ee691701906caf8fd2068742d522f8f"
REPLAY="733f32acdc86ec97fc728a4b124f8dfb9e64f7dbeaae993d81a671c9aa28dd32"
OBS="bf1e9c9887f7a9aedf39ca658cef6ec37916f9fa4aaace1ffd49b97cd7321415"
GATE="99ddcdd2058bd09b19414b4cfdf088acfea09e2b53a5fc0538a432bd03a1d1e1"
HISTORY="47a8e73584fad42a99435815a2eb24f24678f877a82d9ffafabc32485e434085"
KEY=("source","start","assay","tissue","endpoint","stage")


def key(r):
    return tuple(r[k] for k in KEY)


def summary(pair,gate):
    row={}
    loss=[]
    for prefix,obs in zip(("hf","family"),pair,strict=True):
        loss.append({role:obs[role][0] for role in EVALUATION})
        for role in EVALUATION:
            _,gain,n,covered=obs[role]
            for label,count in (("groups",n),("n",covered)):
                require(row.setdefault(role+"_"+label,count)==count,"Different query sets")
            append(row,prefix+"_"+role+"_gain",gain)
    row.update(contrast(*loss))
    for k in ("zsv","gap","test_gap","absolute_gap","absolute_test_gap"):
        same(row["delta_"+k.replace("absolute_","abs_")+"_point"],gate[k])
    require(all(v==DRAWS for k,v in row.items() if k.endswith("_draws")),"Missing draws")
    # Keep the original eligibility and add a separate strength diagnostic.
    strong=all(row[a+"_"+r+"_gain_lo"]>0 for a,r in product(("hf","family"),("val","test")))
    return dict(row,eligible=int(gate["eligible"]),gain=int(gate["gain"]),strong=int(strong))


def sample_queries(blocks,queries,sp):
    ref=queries[ARMS[0]]
    used=set()
    draws={}
    for j,k in enumerate(EVALUATION):
        np.testing.assert_array_equal(ref[k],queries[ARMS[1]][k])
        groups=blocks[ref[k]]
        require(not used.intersection(groups),"Component crosses evaluation roles")
        used.update(groups)
        draws[k]=weights(groups,SEED+10*SOURCES.index(sp)+j)
    return draws


def forecasts(folder,receipt,q,n):
    path=folder/receipt["folder"]/"predictions.npz"
    require(sha(path)==receipt["predictions"],"Changed predictions")
    ids,local=membership(q,n)
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"],ids)
        for k,ix in local.items():
            np.testing.assert_array_equal(data[k],ix)
        return local,{k:data[k].astype(float) for k in data.files if k.endswith(("_selected","_last"))}


def run(root,mapping,reference,targets,folder,replay,gate,history,out):
    cohort=locked(root,mapping,reference)
    outcomes,digest=panel(targets)
    outcomes=tuple(np.asarray(v,dtype=float) if i<2 else v for i,v in enumerate(outcomes))
    m,models=verified(folder)
    r,_=verified(replay)
    g,decisions=verified(gate)
    h,prior=verified(history)
    require(m["scores_sha256"]==g["fit"]==r["fit"]==FIT and m["reference"]==cohort[-1]
            and r["scores_sha256"]==g["replay"]==REPLAY and g["scores_sha256"]==GATE
            and sha(replay/"observed.tsv")==g["observed"]==r["observed"]==OBS
            and h["scores_sha256"]==HISTORY and m["targets"]==h["targets"]==digest,
            "Unregistered reference inputs")
    with (replay/"observed.tsv").open() as f:
        obs={key(a)+(a["mode"],a["method"]):a for a in csv.DictReader(f,delimiter="\t")}
    gates={key(a)+(a["condition"],):a for a in decisions if a["axis"]=="filter"}
    fits={(a["source"],a["method"],a["start"],a["mode"]):a for a in models}
    old={(a["source"],a["channel"],a["endpoint"],a["stage"],a["mode"]):a
         for a in prior if a["arch"]=="bpnet_lite"}
    require((len(obs),len(gates),len(fits),len(old))==(768,384,24,128),"Incomplete inputs")
    plans={(t["source"],t["method"]):(t,q) for t,q in assignments(cohort) if t["draw"]==0}
    rows=[]
    for assay,sp in PRIMARY.items():
        queries={arm:plans[sp,arm][1] for arm in ARMS}
        draws=sample_queries(cohort[2],queries,sp)
        channels=[c for c in CHANNELS if c.startswith(assay+"_")]
        for seed,mode in product(INITIAL,(assay,"shared")):
            start=str(seed)
            data={}
            for arm in ARMS:
                a=fits[sp,arm,start,mode]
                require(a["assignment"]==plans[sp,arm][0]["assignment"],"Changed assignment")
                data[arm]=forecasts(folder,a,queries[arm],len(cohort[0]))
            for c,e,s in product(channels,ENDPOINTS,STAGES):
                tissue=c.split("_")[1]
                k=sp,start,assay,tissue,e,s
                pair=[]
                for arm in ARMS:
                    local,preds=data[arm]
                    forecast=preds["_".join((c,e,s))]
                    pair.append(role_estimates(outcomes,c,e,forecast,queries[arm],local,draws,obs[k+(mode,arm)]))
                row=summary(pair,gates[k+(mode,)])
                if seed==INITIAL[0]:
                    historical=old[sp,c,e,s,mode]
                    for field,v in row.items():
                        if field in historical:
                            same(v,historical[field])
                rows.append(dict(zip(KEY,k),mode=mode,**row))
    require(len(rows)==128,"Incomplete primary comparisons")
    out.mkdir()
    save(out,rows,fit=FIT,replay=REPLAY,gate=GATE,history=HISTORY,targets=digest,seed=SEED,draws=DRAWS,
         note="Reference only. Same component draws across policies, modes and starts. Pointwise intervals.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","targets","folder","replay","gate","history","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
