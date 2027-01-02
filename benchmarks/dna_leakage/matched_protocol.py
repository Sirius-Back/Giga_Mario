"""Block unmatched input, output and tuning contrasts. Replay frozen head assignments."""
import argparse
import hashlib
from itertools import combinations
from pathlib import Path
import numpy as np
from external_context import distances,overlap
from frozen_tissue import load,source_order,EXTERNAL,COHORT
from external_fit import MODELS,ROLES,MODES,design
from intervention import verified
from zsv import save

REQUIRED=("assembly","input_bp","scored_bp","target","shift","strand","normalization",
          "scaler_fit","loss","optimizer","updates","search_trials","selection","network_seed",
          "pretraining_scope","training_mode","protocol","allocation","role_digest")


def matched(a,b):
    for x in (a,b):
        if any(k not in x or x[k] is None or x[k]=="" for k in REQUIRED):
            raise ValueError("Missing protocol setting")
        if x["protocol"]!="common" or x["selection"]!="source_val" or x["scaler_fit"]!="train":
            raise ValueError("Native or evaluation-tuned arm")
        if x["training_mode"] not in ("readout","adapter","full","scratch"):
            raise ValueError("Undeclared trainable layers")
        if x["pretraining_scope"] not in ("unknown","seen","excluded"):
            raise ValueError("Unverified pretraining scope")
        if min(x["input_bp"],x["scored_bp"],x["updates"],x["search_trials"])<=0 or (
                x["scored_bp"]>x["input_bp"] or x["shift"]<0):
            raise ValueError("Invalid budget")
    mismatch=[k for k in REQUIRED if a[k]!=b[k]]
    if mismatch:
        raise ValueError("Unmatched "+", ".join(mismatch))
    return "pretraining excluded" if a["pretraining_scope"]=="excluded" else "supervised roles only"


def audit_coordinates(rows,q,width,shift):
    for a,b in combinations(ROLES,2):
        d=distances([rows[i] for i in q[a]],[rows[i] for i in q[b]])
        if overlap(d,width,shift):
            raise ValueError("Cross-role context overlap "+a+" "+b)


def digest(q):
    h=hashlib.sha256()
    for k in ROLES:
        h.update(k.encode())
        h.update(np.asarray(q[k],dtype="<i8").tobytes())
    return h.hexdigest()


def run(root,out):
    rows,groups=load(root)
    records=[]
    for sp,g in groups.items():
        for arm,tr in source_order(g,155400):
            q=design(rows,g,sp,tr)
            audit_coordinates(rows,q,300,0)
            template=dict(assembly="hg38/mm10",input_bp=300,scored_bp=300,target="four peaks per assay",
                          shift=0,strand="same oriented input and reverse complement available",normalization="per feature",
                          scaler_fit="train",loss="standardized MSE",optimizer="AdamW .004 .01",
                          updates=50,search_trials=1,selection="source_val",network_seed=15520,
                          pretraining_scope="unknown",training_mode="readout",protocol="common",
                          allocation=155400,role_digest=digest(q))
            for model in MODELS:
                src=root/("tissue_mlp" if model=="tissue_mlp" else "heads/"+model)
                m,_=verified(src)
                if (m["cohort"]!=COHORT or m["external"]!=EXTERNAL or m["model"]!=model):
                    raise ValueError("Mismatched data")
                for mode in MODES:
                    with np.load(src/f"{sp}_155400_{arm}_{mode}"/"predictions.npz") as f:
                        observed={k:f["ids"][f[k]] for k in ROLES}
                        for i in range(2 if mode=="shared" else 1):
                            curve=f["history"]
                            np.testing.assert_array_equal(curve[curve[:,1]==i,0],np.arange(1,51))
                        actual=dict(template,role_digest=digest(observed),network_seed=m["network"],updates=m["epochs"])
                        claim=matched(template,actual)
                        records.append(dict(source=sp,method=arm,model=model,mode=mode,claim=claim,
                                            representation="engineered" if model=="tissue_mlp" else "frozen",
                                            **actual))
    out.mkdir()
    save(out,records,external=EXTERNAL,cohort=COHORT,
         scope="Roles, coordinates, seed and history replayed. Other settings declared from external_fit. No equality of pretraining, feature scales or compute is implied.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
