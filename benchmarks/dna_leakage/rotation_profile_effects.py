"""Source-only stopping and paired comparisons on the historical profile rotations."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from fixed_queries import ARMS, INITIAL
from intervention import verified
from profile_panel import CHANNELS
from quantitative_contrasts import METRICS
from quantitative_fit import EPOCHS
from quantitative_replay import ENDPOINTS
from refit_ledger import require
from rotation_profile_replay import FIT_COMMIT, JOBS, PREFLIGHT
from rotation_panel import protocol
from zsv import save

REPLAY="6bcb235b334ee913588f5d701c1e55afc0cfd613"
OUTCOMES=("zsv","absolute_gap","absolute_test_gap")
ARCHS=("gc_cpg","bpnet_lite")
PRIMARY={"atac":"mouse","ctcf":"human"}


def readout(r):
    x={k:float(r[k]) for k in (*METRICS,"selection_skill","source_val")}
    require(all(np.isfinite(v) for v in x.values()),"Undefined profile score")
    require(abs(x["selection_skill"]-1+x["source_val"]/float(r["source_val_null"]))<1e-10,
            "Incorrect source skill")
    for role,k in (("val","gap"),("test","test_gap")):
        require(abs(x["zsv"]-x[role]-x[k])<1e-10 and abs(abs(x[k])-x["absolute_"+k])<1e-10,
                "Invalid gap")
    learned=True
    for role in ("train","source_val","val","test"):
        ok=float(r[role])<float(r[role+"_null"])
        if role in ("val","test"):
            ok &= (float(r[role+"_rho"])>0 if r["endpoint"]=="level" else
                   float(r[role])<float(r[role+"_uniform"]))
        require(ok==int(r[role+"_pass"]),"Gate mismatch")
        learned &= ok
    require(learned==int(r["learned"]),"Learning flag depends on wrong roles")
    return dict(x,learned=learned,epoch=int(r["epoch"]),picked=int(r["picked"]),
                counts=tuple(int(r[k+"_n"]) for k in ("val","test","zsv")))


def pair(a,b):
    require(a["counts"]==b["counts"],"Unpaired target denominators")
    distance=abs(a["selection_skill"]-b["selection_skill"])
    d={k:a[k]-b[k] for k in METRICS}
    learned=a["learned"] and b["learned"]
    return dict(learned=int(learned),distance=distance,eligible=int(learned and distance<=.05),
                gain=int(all(d[k]>0 for k in OUTCOMES)),**d)


def compare(g,assay):
    x,y,u,v=g
    first,second=pair(x,y),pair(u,v)
    left,right=pair(x,u),pair(y,v)
    filters=first["eligible"] and second["eligible"]
    modes=left["eligible"] and right["eligible"]
    for axis,keys,items in (("filter",(assay,"shared"),(first,second)),("mode",ARMS,(left,right))):
        for label,item in zip(keys,items):
            yield dict(axis=axis,condition=label,filters=filters,modes=modes,**item,
                       **{"reduction_"+k:"" for k in OUTCOMES})
    reduction={k:abs(first[k])-abs(second[k]) for k in OUTCOMES}
    safe=all(r>0 for r in reduction.values()) and u["zsv"]<=x["zsv"] and v["zsv"]<=y["zsv"]
    yield dict(axis="interaction",condition="single_minus_joint",filters=filters,modes=modes,
               learned=int(first["learned"] and second["learned"]),eligible=int(filters and modes),
               distance=max(i["distance"] for i in (first,second,left,right)),gain=int(safe),
               **{k:first[k]-second[k] for k in METRICS},
               **{"reduction_"+k:r for k,r in reduction.items()})


def stop(curves):
    require(len(curves) in (4,8),"Expected a quartet or two paired quartets")
    scores=np.array([[r["source_val"] for r in h] for h in curves])
    require(scores.shape==(len(curves),EPOCHS) and np.isfinite(scores).all(),"Missing source epoch")
    return int(np.argmin(scores.mean(0)))


def load(base,archs):
    provenance={}
    bank=defaultdict(list)
    fixed={}
    for i,(arch,t,sp) in enumerate(JOBS):
        if arch not in archs:
            continue
        meta,rows=verified(base/str(i))
        spec=dict(slot=i,preflight=PREFLIGHT,fit_commit=FIT_COMMIT,commit=REPLAY,**protocol())
        require(len(rows)==2560 and all(meta[k]==v for k,v in spec.items()),"Unexpected replay")
        provenance[str(i)]=meta["scores_sha256"]
        for r in rows:
            require((r["arch"],int(r["rotation"]),r["source"])==(arch,t,sp),"Mislabelled fit")
            mode,arm,start=r["mode"],r["method"],int(r["start"])
            if arm=="family":
                key=arch,sp,start,mode
                require(fixed.setdefault(key,r["forecast"])==r["forecast"],"Family forecast drift")
            bank[arch,t,sp,start,r["channel"],r["endpoint"],mode,arm].append(readout(r))
    require(len(fixed)==12*len(archs) and len(bank)==768*len(archs),"Missing cells")
    for h in bank.values():
        require([r["epoch"] for r in h]==list(range(1,EPOCHS+1)),"Misordered epochs")
        picked=min(h,key=lambda r:r["source_val"])["epoch"]
        require(all(r["picked"]==picked for r in h),"Changed source minimum")
    return bank,provenance


def evaluate(bank,archs):
    for t,sp,start,c,e in product(range(3),PRIMARY.values(),INITIAL,CHANNELS,ENDPOINTS):
        assay,tissue=c.split("_")
        tag=dict(rotation=t,source=sp,start=start,assay=assay,tissue=tissue,endpoint=e,
                 primary=int(sp==PRIMARY[assay]))
        order=list(product((assay,"shared"),ARMS))
        series={a:[bank[a,t,sp,start,c,e,m,b] for m,b in order] for a in archs}
        joint=stop(sum(series.values(),[])) if len(archs)==2 else None
        for arch,curves in series.items():
            stages=dict(selected=[h[h[0]["picked"]-1] for h in curves],
                        last=[h[-1] for h in curves])
            k=stop(curves)
            stages["common"]=[h[k] for h in curves]
            if joint is not None:
                stages["across"]=[h[joint] for h in curves]
            for stage,g in stages.items():
                epochs=",".join(str(r["epoch"]) for r in g)
                for d in compare(g,assay):
                    yield dict(tag,arch=arch,stage=stage,epochs=epochs,**d)
        if joint is not None:
            for j,(mode,arm) in enumerate(order):
                x,y=[series[a][j][joint] for a in archs]
                require(x["epoch"] == y["epoch"] == joint + 1, "Mismatched architecture epoch")
                yield dict(tag,arch="gc_minus_bpnet",stage="across",epochs=str(x["epoch"]),
                           axis="architecture",condition=mode+"_"+arm,filters="",modes="",
                           **pair(x,y),**{"reduction_"+k:"" for k in OUTCOMES})


def run(base,out,composition=False):
    archs=ARCHS[:1] if composition else ARCHS
    bank,source=load(base,archs)
    results=list(evaluate(bank,archs))
    require(len(results)==(2880 if composition else 8448),"Wrong number of comparisons")
    out.mkdir()
    save(out,results,replays=source,internal=True,composition_only=composition)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--composition",action="store_true")
    run(**vars(p.parse_args()))
