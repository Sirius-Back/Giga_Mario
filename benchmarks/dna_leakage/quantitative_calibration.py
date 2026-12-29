"""Post hoc signal-level calibration with disjoint target support on the fixed pilot."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from external_fit import ROLES
from intervention import verified
from profile_panel import CHANNELS, sha
from quantitative_contrasts import BASE, STAGES, cell_data, same
from quantitative_fit import ARCHS, MODES, build, inputs, membership, prepare, select
from quantitative_grid import ARMS, GROUPS, SOURCES, check_windows, locked, panel, plan
from quantitative_metrics import spearman
from quantitative_replay import FILES
from reciprocal_calibration import SIZES, TARGET, correction, reserve
from zsv import save

SEEDS=range(156700,156720)
FILTERS=(BASE,"family")


def support_pool(cohort,source):
    rows,data,blocks=cohort[:3]
    records=[dict(block=b,species=r["species"]) for r,b in zip(rows,blocks)]
    support=reserve(records,data,source)
    q={k:data[source+"_"+k] for k in ROLES[1:]}
    q["train"]=list(set().union(*(set(data[source+"_"+a]) for a in ARMS)))
    if len(set(blocks[support]))!=len(support) or set(blocks[support])&set(blocks[np.concatenate(list(q.values()))]):
        raise ValueError("Support overlaps ordered panel")
    check_windows(rows,dict(q,support=support))
    return support


def moments(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.ndim!=1 or p.shape!=y.shape or not len(y) or not np.isfinite([y,p]).all():
        raise ValueError("Expected finite paired observations")
    return dict(n=len(y),y=y.mean(),p=p.mean(),var_y=y.var(),var_p=p.var(),
                cov=np.mean((y-y.mean())*(p-p.mean())),rho=spearman(y,p))


def decompose(m,intercept,slope,constant):
    if not np.isfinite([intercept,slope,constant]).all() or slope<0:
        raise ValueError("Bad calibration")
    bias=intercept+slope*m["p"]-m["y"]
    centered=m["var_y"]+slope**2*m["var_p"]-2*slope*m["cov"]
    if centered < -1e-10:
        raise ValueError("Inconsistent centered loss")
    return dict(mean_error=bias,bias2=bias**2,centered=max(0.,centered),
                loss=bias**2+max(0.,centered),null=m["var_y"]+(constant-m["y"])**2,
                rho=m["rho"] if slope>0 else np.nan)


def policies(q,support):
    if any(set(support)&set(q[k]) for k in ROLES) or len(set(support))!=len(support) or len(support)<max(SIZES):
        raise ValueError("Missing or repeated support")
    yield "raw","raw",-1,q["train"]
    for method in ("shift","affine"):
        yield "source",method,-1,q["source_val"]
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(support)
        for size in SIZES:
            for method in ("shift","affine"):
                yield "target",method,seed,order[:size]


def evaluate(y,p,q,support,record):
    summary={k:moments(y[q[k]],p[q[k]]) for k in TARGET}
    trained=y[q["train"]].mean()
    for role,stats in summary.items():
        raw=decompose(stats,0.,1.,trained)
        same(record[role],raw["loss"])
        same(record[role+"_rho"],raw["rho"])
        same(record[role+"_null"],raw["null"])
    for origin,kind,seed,idx in policies(q,support):
        xy=p[idx,None],y[idx,None]
        a,b=correction(*xy,kind)
        a,b=float(a[0]),float(b[0])
        constant=xy[1].mean()
        row=dict(origin=origin,kind=kind,seed=seed,n=len(idx),intercept=a,slope=b,
                 reference_mean=constant,train_mean=trained,
                 calibration_ids=hashlib.sha256(np.asarray(idx,dtype="<i8").tobytes()).hexdigest())
        for role,stats in summary.items():
            terms=decompose(stats,a,b,constant)
            row.update({role+"_"+k:v for k,v in terms.items()})
            row[role+"_train_null"]=float(record[role+"_null"])
            row[role+"_mean"]=stats["y"]
            row[role+"_variance"]=stats["var_y"]
            row[role+"_n"]=stats["n"]
            row[role+"_pass"]=int(terms["loss"]<terms["null"] and terms["rho"]>0)
        for role,label in (("val","gap"),("test","test_gap")):
            for k in ("loss","bias2","centered"):
                row[label+"_"+k]=row["zsv_"+k]-row[role+"_"+k]
            same(row[label+"_loss"],row[label+"_bias2"]+row[label+"_centered"])
            row["absolute_"+label]=abs(row[label+"_loss"])
        yield row


def forecasts(path,mode,arch,q,seq,targets,support,records):
    """Use archived scores on all original roles. Only the support needs new predictions."""
    import torch

    _,summary=verified(path)
    folder=path/mode
    for field,name in FILES.items():
        if {r[field] for r in summary if r["mode"]==mode}!={sha(folder/name)}:
            raise ValueError("Damaged fitting artifact")
    state=torch.load(folder/"states.pt",map_location="cpu",weights_only=True)
    ids,local=membership(q,len(seq))
    all_ids=np.concatenate([ids,support])
    tr=local["train"]
    cols=select(mode)
    level,_,ends=targets
    x,mx,sx=inputs([seq[i] for i in all_ids],tr,arch)
    center,scale,coverage=prepare(level[ids][:,cols],ends[ids][:,cols],tr)
    for k,v in dict(x_mu=mx,x_sd=sx,center=center,scale=scale,coverage=coverage).items():
        np.testing.assert_array_equal(state[k].numpy(),v)
    model=build(arch)
    x=torch.from_numpy(x)
    cache={}
    with np.load(folder/"predictions.npz",allow_pickle=False) as data,torch.inference_mode():
        np.testing.assert_array_equal(data["ids"],ids)
        for k in ROLES:
            np.testing.assert_array_equal(data[k],local[k])
        for j,col in enumerate(cols):
            c=CHANNELS[col]
            for stage in STAGES:
                r=records[c,"level",stage,mode][0]
                epoch=int(r["epoch"])
                if epoch not in cache:
                    model.load_state_dict(state["states"][epoch],strict=True)
                    model.eval()
                    raw=[model(batch)[0][:,cols].numpy().astype(float) for batch in x.split(128)]
                    cache[epoch]=np.concatenate(raw)*scale+center
                p=np.full(len(seq),np.nan)
                p[all_ids]=cache[epoch][:,j]
                stored=data[c+"_level_"+stage]
                np.testing.assert_allclose(p[ids],stored,rtol=1e-5,atol=1e-6)
                p[ids]=stored
                yield c,stage,p,level[:,col].astype(float),r


def run(root,mapping,reference,targets,base,out):
    import torch
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cohort=locked(root,mapping,reference)
    outcomes,digest=panel(targets)
    receipt,_=verified(base/"contrasts")
    if receipt["slot"]!=0 or receipt["targets"]!=digest or receipt["assignment_source"]!=cohort[-1]:
        raise ValueError("Wrong pilot")
    seq=[r["dna"] for r in cohort[0]]
    pools={s:support_pool(cohort,s) for s in SOURCES}
    if any(len(x)!=969 for x in pools.values()):
        raise ValueError("Unexpected fixed support size")
    result=[]
    for tag,q in plan(cohort,0):
        sp,arm=tag["source"],tag["method"]
        if arm not in FILTERS:
            continue
        for arch in ARCHS:
            name="_".join((sp,arm,arch))
            rec,m=cell_data(base,tag,q,arch,outcomes[2],digest,cohort[-1])
            if receipt["replays"][name]!=m["scores_sha256"] or m["torch"]!=torch.__version__:
                raise ValueError("Changed pilot or torch version")
            for mode in MODES:
                path=base/"cells"/name
                for c,stage,p,y,r in forecasts(path,mode,arch,q,seq,outcomes,pools[sp],rec):
                    label=dict(source=sp,method=arm,arch=arch,mode=mode,channel=c,stage=stage,
                               epoch=r["epoch"],original_pass=r["pass_skill"],assignment=r["assignment"])
                    result.extend(dict(label,**row) for row in evaluate(y,p,q,pools[sp],r))
            print(name,len(result),flush=True)
    if len(result)!=256*(3+2*len(SIZES)*len(SEEDS)):
        raise ValueError("Incomplete pilot")
    out.mkdir()
    save(out,result,graph=GROUPS,targets=digest,source=receipt["scores_sha256"],torch=torch.__version__,
         support={s:len(x) for s,x in pools.items()},
         note="Descriptive fixed pilot. Target calibration uses labels outside all evaluation roles.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","targets","base","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
