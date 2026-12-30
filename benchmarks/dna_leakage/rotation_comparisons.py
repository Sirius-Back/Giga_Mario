"""Audit one 144-fit internal rotation grid without choosing by holdout."""
from pathlib import Path
import argparse
from collections import defaultdict
import math

from intervention import verified
from refit_ledger import require
from rotation_mlp import grade, SEEDS
from tissue_data import ASSAYS, TISSUES
from zsv import save

KEY=("source","assay","tissue","seed","rotation","stage")
METHODS=("family","naive","hf_w7_t25","hf_w7_t60")
OUTCOMES=("zsv","val_absolute","test_absolute")
SCORES=(*OUTCOMES,"val","test","val_gap","test_gap","val_auc","test_auc","zsv_auc","val_kin","test_kin","zsv_kin")


def check(row):
    x={k:float(v) for k,v in row.items() if k not in (*KEY,"method","mode")}
    require(all(math.isfinite(v) for v in x.values()),"Nonfinite record")
    require(x["zsv_kin"]==0 and 1<=x["epoch"]<=50,"Contamination or invalid epoch")
    require(row["stage"]=="selected" or x["epoch"]==50,"Wrong final epoch")
    for role in ("val","test"):
        gap=x["zsv"]-x[role]
        require(abs(gap-x[role+"_gap"])<1e-10 and abs(abs(gap)-x[role+"_absolute"])<1e-10,
                "Invalid holdout gap")
        if row["method"]=="family":
            require(x[role+"_kin"]==0,"Exposed family")
    require(x["source_val_null"]>0 and abs(1-x["source_val"]/x["source_val_null"]-x["skill"])<1e-10,
            "Source skill drift")
    require(x["learned"]==int(grade(x)),"Incorrect learning flag")
    return x


def pair(a,b):
    # Positive differences on loss outcomes favour b.
    d={k:a[k]-b[k] for k in SCORES}
    learned=bool(a["learned"] and b["learned"])
    distance=abs(a["skill"]-b["skill"])
    return dict(learned=int(learned),distance=distance,eligible=int(learned and distance<=.05),
                two=int(d["zsv"]>0 and d["val_absolute"]>0),
                three=int(all(d[k]>0 for k in OUTCOMES)),**d)


def contrast(ordinary,joint):
    a,b=ordinary
    c,d=joint
    p=pair(a,b)
    q=pair(c,d)
    fixed_modes=bool(p["eligible"] and q["eligible"])
    fixed_filters=bool(pair(a,c)["eligible"] and pair(b,d)["eligible"])
    reduction={k:abs(p[k])-abs(q[k]) for k in OUTCOMES}
    preserved=c["zsv"]<=a["zsv"] and d["zsv"]<=b["zsv"]
    return dict(filters=int(fixed_modes),modes=int(fixed_filters),eligible=int(fixed_modes and fixed_filters),
                stable=int(all(t>0 for t in reduction.values())),preserved=int(preserved),
                protected=int(preserved and all(t>0 for t in reduction.values())),**reduction)


def audit(rows):
    by=defaultdict(dict)
    for r in rows:
        k=tuple(r[t] for t in KEY)
        label=r["method"],r["mode"]
        require(r["source"] in ("human","mouse") and r["assay"] in ASSAYS and r["tissue"] in TISSUES
                and r["seed"] in tuple(map(str,SEEDS)) and r["stage"] in ("selected","last")
                and r["rotation"] in ("0","1","2"),"Unknown panel")
        require(label not in by[k] and r["method"] in METHODS and r["mode"] in (r["assay"],"shared"),
                "Unexpected or repeated arm")
        by[k][label]=check(r)
    require(len(by)==192 and all(len(g)==8 for g in by.values()),"Incomplete grid")
    rows=[]
    for k,g in sorted(by.items()):
        meta=dict(zip(KEY,k))
        for method in METHODS[1:]:
            modes=[meta["assay"],"shared"]
            arms=[(g[method,mode],g["family",mode]) for mode in modes]
            for mode,(a,b) in zip(modes,arms):
                rows.append(dict(**meta,method=method,mode=mode,**pair(a,b),
                                 filters="",modes="",stable="",preserved="",protected=""))
            rows.append(dict(**meta,method=method,mode="interaction",learned="",distance="",two="",three="",
                             **{s:"" for s in SCORES if s not in OUTCOMES},**contrast(*arms)))
    return rows


def summarize(rows):
    panels=defaultdict(list)
    for r in rows:
        key=tuple(r[k] for k in ("source","assay","tissue","method","mode"))
        panels[key].append(r)
    require(len(panels)==144,"Missing results")
    for k,values in sorted(panels.items()):
        require(len(values)==12 and len({(r["rotation"],r["seed"],r["stage"]) for r in values})==12,
                "Missing seed, stage or rotation")
        field="protected" if k[-1]=="interaction" else "three"
        for stage in ("selected","last","both"):
            use=[r for r in values if stage=="both" or r["stage"]==stage]
            blocks=defaultdict(list)
            for r in use:
                blocks[r["rotation"],r["seed"]].append(r)
            valid={i for i,g in blocks.items() if all(r["eligible"] for r in g)}
            gains={i for i,g in blocks.items() if all(r[field] for r in g)}
            def repeated(ids):
                return sum(all((t,str(s)) in ids for s in SEEDS) for t in ("0","1","2"))
            yield dict(zip(("source","assay","tissue","method","mode"),k),stage=stage,n=len(blocks),
                       eligible=len(valid),favorable=len(gains),passed=len(valid&gains),
                       eligible_both_seeds=repeated(valid),passed_both_seeds=repeated(valid&gains),
                       eligible_all=int(len(valid)==6),passed_all=int(len(valid&gains)==6))


def run(grid,out):
    from intergenic_repeats import write
    meta,src=verified(grid)
    require(len(meta["files"])==144 and meta["seeds"]==list(SEEDS),"Unexpected grid manifest")
    rows=audit(src)
    summaries=list(summarize(rows))
    out.mkdir()
    save(out,rows,source=meta["scores_sha256"],filters=meta["filters"],
         summary=write(out/"summary.tsv",summaries),note="Retrospective rotation comparisons. Holdout never gates.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("grid","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
