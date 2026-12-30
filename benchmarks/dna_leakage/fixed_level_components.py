"""Separate mean, scale and covariance effects in the unadjusted BPNet-lite gaps."""
import argparse
import csv
from itertools import product
from math import sqrt
from pathlib import Path

import numpy as np

from fixed_query_intervals import FIT, OBS, REPLAY, forecasts, key
from fixed_queries import ARMS, INITIAL, assignments
from intervention import verified
from profile_panel import CHANNELS, sha
from quantitative_calibration import decompose, moments
from quantitative_contrasts import STAGES, same
from quantitative_fit import MODES, select
from quantitative_grid import SOURCES, locked, panel
from quantitative_metrics import EVALUATION
from refit_ledger import require
from zsv import save

HISTORY="40aeb2da9585ad7e07580d87c8e30b4e5d695327158de9fc829834ac74052b47"
PARTS=("bias2","scale2","association")


def components(y,p,constant):
    stats=moments(y,p)
    raw=decompose(stats,0.,1.,constant)
    sy,sp=sqrt(stats["var_y"]),sqrt(stats["var_p"])
    # Use the covariance identity so even a constant forecast is well defined.
    association=2*(sy*sp-stats["cov"])
    require(association>=-1e-10,"Inconsistent covariance")
    raw.update(mean=stats["y"],forecast_mean=stats["p"],variance=stats["var_y"],
               forecast_sd=sp,covariance=stats["cov"],scale2=(sy-sp)**2,
               association=max(association,0.),n=stats["n"])
    same(raw["loss"],np.mean((np.asarray(y,float)-np.asarray(p,float))**2))
    same(raw["centered"],raw["scale2"]+raw["association"])
    return raw


def gaps(roles):
    result={}
    for role,label in (("val","gap"),("test","test_gap")):
        d={k:roles["zsv"][k]-roles[role][k] for k in ("loss","centered",*PARTS)}
        same(d["loss"],sum(d[k] for k in PARTS))
        result.update({label+"_"+k:v for k,v in d.items()})
        result["absolute_"+label]=abs(d["loss"])
    return result


def describe(y,p,q,local,record):
    train_mean=float(np.mean(y[q["train"]]))
    roles={}
    for k in EVALUATION:
        raw=components(y[q[k]],p[local[k]],train_mean)
        for field,suffix in (("n","_n"),("loss",""),("null","_null"),("rho","_rho")):
            same(raw[field],record[k+suffix])
        roles[k]=raw
    result=dict(train_mean=train_mean,**gaps(roles))
    for label in ("gap","test_gap"):
        same(result[label+"_loss"],record[label])
        same(result["absolute_"+label],record["absolute_"+label])
    for role,values in roles.items():
        result.update({role+"_"+k:v for k,v in values.items()})
    return result


def run(root,mapping,reference,targets,folder,replay,history,out):
    cohort=locked(root,mapping,reference)
    outcomes,digest=panel(targets)
    m,models=verified(folder)
    r,_=verified(replay)
    h,prior=verified(history)
    require(m["scores_sha256"]==r["fit"]==FIT and m["reference"]==cohort[-1]
            and r["scores_sha256"]==REPLAY and sha(replay/"observed.tsv")==r["observed"]==OBS
            and h["scores_sha256"]==HISTORY and m["targets"]==h["targets"]==digest,
            "Reference allocation or calibration history changed")
    with (replay/"observed.tsv").open() as f:
        obs={key(a)+(a["mode"],a["method"]):a for a in csv.DictReader(f,delimiter="\t")}
    fits={(a["source"],a["method"],a["start"],a["mode"]):a for a in models}
    old={(a["source"],a["method"],a["mode"],a["channel"],a["stage"]):a
         for a in prior if a["arch"]=="bpnet_lite" and a["origin"]=="raw"}
    require((len(obs),len(fits),len(old))==(768,24,128),"Incomplete inputs")
    plans={(t["source"],t["method"]):(t,q) for t,q in assignments(cohort) if t["draw"]==0}
    rows=[]
    for sp,arm,start,mode in product(SOURCES,ARMS,map(str,INITIAL),MODES):
        tag,q=plans[sp,arm]
        a=fits[sp,arm,start,mode]
        require(a["assignment"]==tag["assignment"],"Changed model assignment")
        local,preds=forecasts(folder,a,q,len(cohort[0]))
        for col,stage in product(select(mode),STAGES):
            c=CHANNELS[col]
            assay,tissue=c.split("_")
            rec=obs[sp,start,assay,tissue,"level",stage,mode,arm]
            require(rec["assignment"]==tag["assignment"],"Unpaired measurements")
            values=describe(outcomes[0][:,col].astype(float),preds[c+"_level_"+stage],q,local,rec)
            if int(start)==INITIAL[0]:
                v=old[sp,arm,mode,c,stage]
                require(v["epoch"]==rec["epoch"],"Changed stop")
                for name in values.keys() & v.keys():
                    same(values[name],v[name])
            rows.append(dict(source=sp,method=arm,start=start,mode=mode,channel=c,
                             stage=stage,epoch=rec["epoch"],**values))
    require(len(rows)==256,"Missing quantitative output")
    out.mkdir()
    save(out,rows,fit=FIT,replay=REPLAY,history=HISTORY,targets=digest,
         note="Raw forecasts only. Signed gaps decompose linearly. Absolute gaps do not.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","targets","folder","replay","history","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
