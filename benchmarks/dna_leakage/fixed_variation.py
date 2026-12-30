"""Separate changes of BPNet-lite initialization from fixed-query training resamples."""
import argparse
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import median, stdev

from fixed_eligibility import (DRAWS, INITIAL, METRICS, PREFLIGHT, REPLAY, check_host,
                               compute, require, sha, verified)
from nt_transfer import table
from zsv import save

GATE="53b70baff184624679d25377aa4a02a9b7e16e28"
LABEL=("source","assay","tissue","endpoint","primary","stage","axis","condition")
REDUCTIONS=("reduction_zsv","reduction_absolute_gap","reduction_absolute_test_gap")


def checked(base,draw,ledger):
    folder=base/f"draw1648_{draw}"
    replay,old=verified(folder)
    gate,data=verified(base/f"eligible1703_{draw}")
    check_host(replay["host"],draw,False)
    require(gate["diagnostic"] is False and gate["host"]==replay["host"]
            and gate["commit"]==GATE and replay["commit"]==REPLAY
            and gate["preflight"]==replay["preflight"]==PREFLIGHT
            and gate["fit"]==replay["fit"] and gate["draw"]==replay["draw"]==draw
            and gate["replay"]==replay["scores_sha256"]
            and gate["observed"]==replay["observed"]==sha(folder/"observed.tsv"),
            "Unlinked or diagnostic series")
    with (folder/"observed.tsv").open() as f:
        obs=list(csv.DictReader(f,delimiter="\t"))
    expected=list(compute(obs,old,draw,ledger))
    require(len(data)==960 and data==[{k:str(v) for k,v in r.items()} for r in expected],
            "Eligibility or effect mismatch")
    return expected,gate


def flip(x,y):
    # Ties are reported, never counted as reversals.
    return int(x<0<y or y<0<x)


def summarize(reference,samples,metric):
    require(len(samples)==10 and [r["draw"] for r in samples]==list(range(1,11))
            and reference["draw"]==0,"Need one reference and ten ordered resamples")
    base=reference[metric]
    x=[r[metric] for r in samples]
    require(isfinite(base) and all(map(isfinite,x)),"Nonfinite contrast")
    retained=[r for r in samples if r["eligible"]]
    return dict(reference=base,reference_eligible=reference["eligible"],reference_gain=reference["gain"],
                n=len(x),median=median(x),sd=stdev(x),minimum=min(x),maximum=max(x),
                negative=sum(t<0 for t in x),positive=sum(t>0 for t in x),ties=x.count(0),
                flip_vs_reference=sum(flip(base,t) for t in x),learned=sum(r["learned"] for r in samples),
                eligible=len(retained),gains=sum(r["gain"] for r in samples),
                eligible_gains=sum(r["gain"] for r in retained),
                comparable_to_reference=len(retained)*reference["eligible"],
                comparable_flips=reference["eligible"]*sum(flip(base,r[metric]) for r in retained))


def analyze(data):
    groups=defaultdict(dict)
    for r in data:
        key=tuple(r[k] for k in LABEL)
        cell=r["draw"],int(r["start"])
        require(cell not in groups[key] and cell[0] in DRAWS and cell[1] in INITIAL,
                "Unexpected or repeated seed and draw")
        groups[key][cell]=r
    spread,paired=[],[]
    for key,bank in sorted(groups.items()):
        require(len(bank)==22,"Incomplete pairing across starts")
        label=dict(zip(LABEL,key))
        metrics=METRICS+REDUCTIONS if label["axis"]=="interaction" else METRICS
        for metric in metrics:
            for start in INITIAL:
                samples=[bank[i,start] for i in DRAWS if i]
                spread.append(dict(label,metric=metric,start=start,
                                   **summarize(bank[0,start],samples,metric)))
            for i in DRAWS:
                a,b=(bank[i,s] for s in INITIAL)
                x,y=a[metric],b[metric]
                paired.append(dict(label,metric=metric,draw=i,reference=int(i==0),
                                   first=x,second=y,change=y-x,flipped=flip(x,y),
                                   first_eligible=a["eligible"],second_eligible=b["eligible"],
                                   first_gain=a["gain"],second_gain=b["gain"]))
    return spread,paired


def run(base,preflight,out):
    info,plans=verified(preflight)
    require(info["scores_sha256"]==PREFLIGHT,"Wrong query panel")
    ledger={(r["draw"],r["source"],r["method"]):r for r in plans}
    data=[]
    source={}
    for draw in DRAWS:
        rows,meta=checked(base,draw,ledger)
        data.extend(rows)
        source[str(draw)]=meta["scores_sha256"]
    spread,paired=analyze(data)
    # 96 quartets per start at three stops combined. Five contrasts, seven metrics
    # and three additional attenuation measures for the single interaction.
    require(len(spread)==96*38*2 and len(paired)==96*38*11,"Incomplete sensitivity analysis")
    out.mkdir()
    table(out/"starts.tsv",paired)
    save(out,spread,preflight=PREFLIGHT,receipts=source,starts=sha(out/"starts.tsv"),
         initial=list(INITIAL),reference=0,draws=list(DRAWS)[1:],
         note="Change is second minus first. Reference excluded from draw spread. No independent families.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","preflight","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
