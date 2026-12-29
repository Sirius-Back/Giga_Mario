"""Re-score frozen predictions after expanding the reference kinship graph."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from external_fit import ROLES, select, gate, ASSAYS, TISSUES
from frozen_tissue import load
from independent_pairs import rows
from intervention import verified
from liver_fit import INPUT
from scipy.stats import rankdata
from tissue_data import check
from zsv import save

GROUPS = "857f8caec4156fb0968a63b0206a12641ef6ecde9c7fdef413aa78bc0dc15599"


def protect(groups, q, split):
    """Preserve bootstrap multiplicities. Exclude every archived family contact."""
    old = set(groups[:split])
    if any((idx < 0).any() or (idx >= len(groups)).any() or not len(idx) for idx in q.values()):
        raise ValueError("Invalid index")
    if (q["zsv"] < split).any() or any((q[k] >= split).any() for k in ROLES[:-1]):
        raise ValueError("Wrong historical role")
    assigned = {k:set(groups[v]) for k,v in q.items()}
    z = groups[q["zsv"]]
    keep = np.array([v not in old for v in z])
    count = lambda a, b: sum(v in assigned[b] for v in groups[q[a]])
    if not keep.any():
        raise ValueError("No external families remain")
    return keep, dict(n_zsv=len(z), dropped=int((~keep).sum()), kept_groups=len(set(z[keep])),
                      z_train=count("zsv","train"), z_select=count("zsv","source_val"),
                      z_validation=count("zsv","val"), z_test=count("zsv","test"),
                      val_train=count("val","train"), test_train=count("test","train"),
                      selection_train=count("source_val","train"))


def masked(y, p, mean, keep, ref):
    if not (len(y)==len(p)==len(keep)) or not keep.any():
        raise ValueError("Invalid mask")
    if p.ndim == 1:
        p = p[:,None,None]
    elif p.ndim == 2:
        p = p[:,:,None]
    p = np.broadcast_to(p,y.shape)
    brier = lambda use: float(((p[use]-y[use])**2).mean())
    val, test, z = (float(ref[k]) for k in ("val","test","zsv"))
    if not np.isclose(brier(slice(None)),z,atol=1e-10,rtol=0) or not np.isclose(
            z-val,float(ref["gap"]),atol=1e-10,rtol=0):
        raise ValueError("Stored predictions or gap disagree")
    new = brier(keep)
    pos = y[keep].sum(0)
    denom = pos*(keep.sum()-pos)
    auc = np.divide((rankdata(p[keep],axis=0)*y[keep]).sum(0)-pos*(pos+1)/2, denom,
                    out=np.full_like(pos,np.nan,dtype=float),where=denom>0)
    stats = {k+suffix:float(ref[k+suffix]) for k in ROLES for suffix in ("","_null","_auc")}
    if int(gate(stats)) != int(ref["pass_skill"]):
        raise ValueError("Historical gate mismatch")
    stats.update(zsv=new, zsv_null=float(((y[keep]-mean)**2).mean()), zsv_auc=float(auc.mean()))
    return dict(validation=val, test=test, old_zsv=z, zsv=new, change=new-z, old_gap=z-val, gap=new-val,
                test_gap=new-test, old_skill=int(ref["pass_skill"]), skill=int(gate(stats)))


def location(kind, r):
    if kind == "primary_refit":
        return f"{int(r['draw']):04}_{r['source']}_{r['method']}"
    if kind == "liver_refit":
        return f"draw_{int(r['draw']):04}/"+"_".join(r[k] for k in ("source","method","model"))
    if kind == "liver_fixed":
        names = ("source","n","method","subset","model","seed")
    elif kind == "composition":
        names = ("source","method","model","network")
    else:
        names = ("source","allocation","method","mode")
    return "_".join(r[k] for k in names)


def liver_labels(data, q, r):
    sp = r["source"]
    def obs(key, role):
        y = data[key+"_labels"][q[role]]
        if r.get("subset") == "male":
            y = y[:,data[key+"_male"]]
        if r.get("excluded") == key:
            y = np.delete(y,int(r["unit"]),axis=1)
        if not np.isin(y,[0,1]).all() or not y.size:
            raise ValueError("Missing or invalid liver outcome")
        return y.astype(float)
    return obs("human" if sp=="mouse" else "mouse","zsv"), obs(sp,"train").mean()


def recalculate(root, kind, groups, donors, y):
    manifest, records = verified(root)
    folders = defaultdict(list)
    for r in records:
        folders[location(kind,r)].append(r)
    results = []
    for path, group in folders.items():
        with np.load(root/path/"predictions.npz") as f:
            ids = f["ids"]
            local = {k:f[k] for k in ROLES}
            if not np.array_equal(ids,np.unique(ids)) or any(
                    np.any((v<0)|(v>=len(ids))) for v in local.values()):
                raise ValueError("Broken stored index")
            q = {k:ids[v] for k,v in local.items()}
            keep, links = protect(groups,q,8500)
            for r in group:
                assay = r.get("assay","atac")
                if kind.startswith("liver"):
                    z, mean = liver_labels(donors,q,r)
                    p = f[r["stage"]][local["zsv"]]
                else:
                    obs = y[:,select(assay)]
                    z = obs[q["zsv"]].reshape(-1,4,1)
                    mean = obs[q["train"]].mean(0)[:,None]
                    p = f[assay+"_"+r["stage"]][local["zsv"]].astype(float)
                rec = masked(z,p,mean,keep,r)
                keys = {k:r.get(k,"") for k in ("source","method","model","n","subset","seed","draw",
                                                "allocation","mode","network","stage","epoch")}
                results.append(dict(series=kind,assay=assay,**keys,**links,**rec))
    if len(results)!=len(records) or not results:
        raise ValueError("Incomplete panel")
    return manifest["scores_sha256"],results


def run(root, liver, mapping, out, additional=False):
    check(mapping, GROUPS, "sha256")
    cohort,_ = load(root)
    by = list(rows(mapping))
    if len(by)!=len(cohort) or any(int(a["index"])!=i or a["gene"]!=r["gene"]
                                    for i,(a,r) in enumerate(zip(by,cohort))):
        raise ValueError("Identity alignment")
    groups = np.array([r["group"] for r in by],dtype=object)
    y = np.array([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in cohort],dtype=float)
    panel = liver/"liver_auto"
    meta,_ = verified(panel)
    if meta["scores_sha256"]!=INPUT:
        raise ValueError("Liver inputs")
    check(panel/"inputs.npz",meta["arrays"],"sha256")
    with np.load(panel/"inputs.npz") as f:
        donors = dict(f)
    sources = {"tissue_mlp":root/"tissue_mlp", **{m:root/"heads"/m for m in
               ("cad","cad_random","nt_pre","nt_random")}, "composition":liver/"heads_laplas",
               "liver_fixed":liver/"liver_fixed","liver_refit":liver/"liver_refit"}
    if additional:
        sources = {"primary_refit":root/"refit", "threshold":root/"sixty"}
    scores, provenance = [], {}
    for kind, path in sources.items():
        provenance[kind], part = recalculate(path,kind,groups,donors,y)
        scores.extend(part)
        print(kind,len(part),max(r["z_train"] for r in part),max(abs(r["change"]) for r in part),flush=True)
    if additional:
        verify_draws(scores)
    out.mkdir()
    save(out,scores,graph=GROUPS,inputs=provenance,panel=INPUT,
         note="Frozen scores with expanded external exclusion. No retraining or reselection. Multiplicities retained.")


def verify_draws(scores):
    planned = {(str(d),sp,arm,a) for d in range(999) for sp in ("human","mouse")
               for arm in ("family","hf_w7_t25") for a in ASSAYS}
    fixed = {(str(d),sp,a,t) for d in range(155400,155420) for sp in ("human","mouse")
             for a in ASSAYS for t in ("selected","last")}
    for r in scores:
        if r["series"]=="primary_refit" and r["stage"]=="selected":
            planned.remove((r["draw"],r["source"],r["method"],r["assay"]))
        elif r["series"]=="threshold" and r["method"]=="hf_w7_t60":
            fixed.remove((r["allocation"],r["source"],r["assay"],r["stage"]))
        else:
            raise ValueError("Unexpected additional run")
    if planned or fixed:
        raise ValueError("Incomplete primary refit or threshold grid")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","liver","mapping","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--additional",action="store_true")
    run(**vars(p.parse_args()))
