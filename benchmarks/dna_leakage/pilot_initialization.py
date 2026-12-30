"""Initialization controls at equal epochs and a diagnostic of forecast composition."""
import argparse
import csv
from pathlib import Path
import hashlib

import numpy as np

from encoder_common import evaluate
from intergenic_repeats import write
from intervention import verified
from pilot_bootstrap import LABELS,ROLES,collect
from refit_ledger import require
from zsv import save

ORIGINS=("random","pretrained")
ARMS=("family","hf_w7_t25")


def stop(curves,assay):
    expected={(o,f,m) for o in ORIGINS for f in ARMS for m in (assay,"shared")}
    require(set(curves)==expected,"Missing initialization or model")
    values=[]
    for key in sorted(expected):
        series=curves[key]
        require(set(series)==set(range(1,21)),"Incomplete trajectory")
        values.append([float(series[e]["source_val"]) for e in range(1,21)])
    x=np.array(values)
    require(np.isfinite(x).all() and (x>=0).all() and (x<=1).all(),"Invalid selection loss")
    return int(np.argmin(x.mean(axis=0)))+1


def forecast(x,y):
    # Regress predictions, never labels. Evaluation roles play no part in the fit.
    v=x["val"]
    require(v.shape[1]==3 and np.linalg.matrix_rank(v)==3,"Degenerate composition")
    coefficients=np.linalg.lstsq(v,y["val"],rcond=None)[0]
    for k in ("test","zsv"):
        obs=y[k]
        pred=x[k]@coefficients
        residual=np.square(pred-obs).sum()
        total=np.square(obs-obs.mean(axis=0)).sum()
        yield dict(role=k,residual=residual,total=total,r2=1-residual/total if total>0 else "")


def panel(path,labels,sp,arch,assay,tune,hashes):
    curves={}
    fits=[]
    digests={}
    for origin in ORIGINS:
        for arm in ARMS:
            for mode in (assay,"shared"):
                key=origin,arm,mode
                name=f"{origin}_{arm}_{mode}_{tune}"
                d=path/name
                h=d/"history.tsv"
                m,_=verified(d)
                digests[name]=hashlib.sha256(h.read_bytes()).hexdigest()
                require(digests[name]==m["files"]["history.tsv"] and hashes[name]==m["files"]["predictions.npz"],
                        "Changed history or forecasts")
                with h.open() as f:
                    rows=[r for r in csv.DictReader(f,delimiter="\t") if r["assay"]==assay]
                require(len(rows)==20,"Wrong history size")
                curves[key]={int(r["epoch"]):r for r in rows}
                with np.load(d/"predictions.npz",allow_pickle=False) as pack:
                    x={}
                    for role in ROLES:
                        rows=[labels[role][int(i)] for i in pack["ids"][pack[role]]]
                        x[role]=np.array([[1,int(r["gc"]),int(r["cpg"])] for r in rows],float)
                    for stage in ("selected","last"):
                        pred=pack[assay+"_"+stage]
                        values={r:pred[pack[r]] for r in ROLES}
                        for result in forecast(x,values):
                            fits.append(dict(source=sp,arch=arch,assay=assay,tune=tune,origin=origin,
                                             method=arm,mode=mode,stage=stage,**result))
    chosen=stop(curves,assay)
    effects=[]
    for arm in ARMS:
        for mode in (assay,"shared"):
            for e in range(1,21):
                a,b=[evaluate(curves[o,arm,mode][e]) for o in ORIGINS]
                matched=a["learned"] and b["learned"] and abs(a["skill"]-b["skill"])<=.05
                effects.append(dict(source=sp,arch=arch,assay=assay,tune=tune,method=arm,mode=mode,epoch=e,
                    selected=int(e==chosen),learned_random=a["learned"],learned_pretrained=b["learned"],
                    matched=int(matched),**{k:a[k]-b[k] for k in a if k!="learned"}))
    return effects,fits,digests


def run(nt,ph,composition,source,out):
    info,targets=verified(composition)
    require(info["scores_sha256"]==LABELS,"Changed cohort")
    labels={k:{int(r["index"]):r for r in targets if r["source"]==source and r["role"]==k} for k in ROLES}
    rows,composition_rows=[],[]
    histories,inputs,roster={},{},{}
    for arch,root in (("nt",nt),("ph",ph)):
        _,inputs[arch],hashes=collect(root,arch,source,labels,roster)
        histories[arch]={}
        for assay in ("atac","ctcf"):
            for tune in (0,1):
                a,b,h=panel(root/("transfer_"+source),labels,source,arch,assay,tune,hashes)
                rows.extend(a)
                composition_rows.extend(b)
                histories[arch].update(h)
    require(len(rows)==640 and len(composition_rows)==256,"Incomplete analysis")
    out.mkdir()
    save(out,rows,inputs=inputs,histories=histories,labels=LABELS,
         regression=write(out/"regression.tsv",composition_rows),
         note="Random minus pretrained. One initialization per encoder. Composition predicts forecasts only.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("nt","ph","composition","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--source",choices=("mouse","human"),required=True)
    run(**vars(p.parse_args()))
