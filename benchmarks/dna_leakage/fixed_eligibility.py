"""Recompute paired BPNet-lite eligibility without using external success."""
import argparse
import csv
from itertools import product
from pathlib import Path

from fixed_cpu_audit import PREFLIGHT
from fixed_draw_audit import STAGES
from fixed_queries import ARMS, DRAWS, INITIAL
from intervention import verified
from profile_panel import CHANNELS, sha
from quantitative_contrasts import METRICS
from quantitative_replay import ENDPOINTS
from refit_ledger import require
from rotation_profile_effects import PRIMARY, compare, readout
from zsv import save

REPLAY="e5726b3f045c27405823672f2fab881e31544183"
KEY=("source","start","assay","tissue","endpoint","stage")


def check_host(host,draw,diagnostic):
    expect="orthrus-1" if diagnostic else "kraken"
    require(host.split(".")[0]==expect and draw in DRAWS and (not diagnostic or draw==0),
            "Wrong replay host or draw")


def eligibility(r):
    # readout also verifies these four flags against losses and appropriate nulls.
    learned=int(all(int(r[k+"_pass"]) for k in ("train","source_val","val","test")))
    return readout(dict(r,learned=learned,picked=r["epoch"]))


def compute(observations,previous,draw,ledger):
    bank={tuple(r[k] for k in KEY)+(r["mode"],r["method"]):r for r in observations}
    old={tuple(r[k] for k in KEY)+(r["axis"],r["condition"]):r for r in previous}
    require(len(bank)==len(observations)==768 and len(old)==len(previous)==960,
            "Incomplete or repeated fixed comparisons")
    for sp,start,channel,e,stage in product(("human","mouse"),INITIAL,CHANNELS,ENDPOINTS,STAGES):
        assay,tissue=channel.split("_")
        key=(sp,str(start),assay,tissue,e,stage)
        tag=dict(zip(KEY,key))
        group=[]
        for mode,arm in product((assay,"shared"),ARMS):
            r=bank[key+(mode,arm)]
            ref=ledger[str(draw),sp,arm]
            require(int(r["draw"])==draw and int(r["available"])==1 and int(r["zsv_kin"])==0
                    and all(r[k]==ref[k] for k in ("assignment","unique_train","val_kin","test_kin","zsv_kin")),
                    "Fixed assignments changed")
            group.append(eligibility(r))
        epochs=[r["epoch"] for r in group]
        require(all(1<=i<=20 for i in epochs) and (stage=="selected" or len(set(epochs))==1)
                and (stage!="last" or epochs[0]==20),"Invalid stopping rule")
        for d in compare(group,assay):
            axis=d["axis"]
            r=old[key+("supervision" if axis=="mode" else axis,d["condition"])]
            require(int(r["draw"])==draw and all(abs(float(r["delta_"+k])-d[k])<1e-10
                    for k in METRICS),"Different paired effect")
            legacy=int(r["all_matched" if axis=="interaction" else "full_output_matched"])
            require(legacy<=d["eligible"],"Removing the external condition removed an eligible pair")
            yield dict(draw=draw,**tag,primary=int(sp==PRIMARY[assay]),legacy=legacy,
                       added=d["eligible"]-legacy,**d)


def run(preflight,folder,out,diagnostic=False):
    m,plans=verified(preflight)
    meta,previous=verified(folder)
    draw=meta["draw"]
    check_host(meta["host"],draw,diagnostic)
    require(meta["commit"]==REPLAY and m["scores_sha256"]==meta["preflight"]==PREFLIGHT
            and meta["observed"]==sha(folder/"observed.tsv"),"Unregistered replay")
    index={(r["draw"],r["source"],r["method"]):r for r in plans}
    with (folder/"observed.tsv").open() as f:
        observations=list(csv.DictReader(f,delimiter="\t"))
    rows=list(compute(observations,previous,draw,index))
    require(len(rows)==960,"Missing fixed comparison")
    out.mkdir()
    save(out,rows,draw=draw,host=meta["host"],diagnostic=diagnostic,replay=meta["scores_sha256"],
         observed=meta["observed"],fit=meta["fit"],preflight=PREFLIGHT)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("preflight","folder","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--diagnostic",action="store_true")
    run(**vars(p.parse_args()))
