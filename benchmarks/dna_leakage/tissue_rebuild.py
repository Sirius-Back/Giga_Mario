"""Rebuild the four-tissue evaluation on historical, expanded identity groups."""
import argparse
import hashlib
from multiprocessing import get_context
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from external_boot import deltas
from external_fit import dataset, fit, gc_control, ROLES
from frozen_tissue import EXTERNAL, COHORT
from identity_rescore import GROUPS
from independent_pairs import rows as read_rows, write
from liver_fit import assignment
from liver_rebuild import assign_groups
from liver_refit import resample
from tissue_data import ASSAYS, check
from tissue_fit import select
from zsv import save

ARMS=("naive","family","hf_w7_t25","hf_w7_t60")
SOURCES=("human","mouse")
ORDERS=range(155400,155420)


def roles(rows, pools, mapping):
    check(mapping,GROUPS,"sha256")
    by=list(read_rows(mapping))
    if len(by)!=len(rows) or any(int(r["index"])!=i or r["gene"]!=rows[i]["gene"] for i,r in enumerate(by)):
        raise ValueError("Membership identity mismatch")
    data={sp+"_"+k:v for sp,pool in pools.items() for k,v in pool.items()}
    new,items,ledger=assign_groups(data,rows,[r["group"] for r in by],set(range(len(rows))),8500,arms=ARMS)
    for sp in SOURCES:
        sizes=[len(new[sp+"_"+k]) for k in ("source_val","val","test","zsv")]
        if sizes!=[150,425,425,293 if sp=="human" else 271]:
            raise ValueError("Unexpected evaluation size")
        if min(len(new[sp+"_"+k]) for k in ARMS)<550:
            raise ValueError("Insufficient matched training budget")
    return new,items,ledger


def validate(blocks, q, arm, n=550):
    if len(q["train"])!=n:
        raise ValueError("Wrong training count")
    ids={k:set(blocks[v]) for k,v in q.items()}
    counts={k+"_kin":sum(b in ids["train"] for b in blocks[q[k]]) for k in ROLES[1:]}
    for j,k in enumerate(ROLES):
        for other in ROLES[j+1:]:
            if k=="train" and other in ("val","test") and arm not in ("family","family_gc"):
                continue
            if ids[k]&ids[other]:
                raise ValueError(f"Forbidden overlap {k} {other}")
    return counts


def allocate(data, rows, blocks, order, draw, gc=None):
    if order not in ORDERS:
        raise ValueError("Unregistered order")
    plans={}
    for sp in SOURCES:
        for arm in ARMS:
            q=assignment(data,rows,sp,order,arm,550)
            if q is None:
                raise ValueError("Exhausted training set")
            plans[sp,arm]=q
        if gc is not None:
            if draw>=0:
                raise ValueError("Composition match is a fixed-order control")
            g={k:data[sp+"_"+k] for k in ("pool",*ARMS)}
            tr=gc_control(g,order,gc)
            plans[sp,"family_gc"]=dict(plans[sp,"family"],train=tr)
    if draw<0:
        return plans,0,0
    return resample(blocks,plans,1600000+draw)


def directory(sp,arm,mode):
    return sp+"_"+arm+"_"+mode


def draw(spec):
    j,order,seed=spec
    data,rows,blocks,x,y,gc,out,traditional,modes=STATE
    plans,strata,singletons=allocate(data,rows,blocks,order,j,gc if j<0 else None)
    name=f"refit_{j:04d}" if j>=0 else f"fixed_{order}"
    records=[]
    with TemporaryDirectory(prefix="dna12_") as tmp, ZipFile(out/(name+".zip"),"x",allowZip64=True) as z:
        for (sp,arm),q in plans.items():
            counts=validate(blocks,q,arm)
            digest=hashlib.sha256(b"".join(q[k].astype("<i8").tobytes() for k in ROLES)).hexdigest()
            for mode in modes:
                path=Path(tmp)/directory(sp,arm,mode)
                for rec in fit(x,y,q,mode,seed,traditional,path):
                    records.append(dict(draw=j,source=sp,method=arm,order=order,seed=seed,mode=mode,
                                        train_n=len(q["train"]),unique_train=len(set(q["train"])),
                                        zsv_n=len(q["zsv"]),strata=strata,singletons=singletons,
                                        assignment=digest,**counts,**rec))
                for file in ("predictions.npz","states.pt"):
                    z.write(path/file,path.name+"/"+file)
    return records


def run_grid(root, mapping, out, workers, x, y, rows, pools, schedule, model, modes, traditional, **meta):
    import torch
    global STATE
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data,items,ledger=roles(rows,pools,mapping)
    blocks=np.array([r["block"] for r in items],dtype=object)
    gc=np.array([(r["dna"].count("G")+r["dna"].count("C"))/300 for r in items])
    for sp in SOURCES:
        for role in (*ARMS,*ROLES[1:]):
            if not np.isfinite(x[data[sp+"_"+role]]).all():
                raise ValueError("Missing representation "+sp+" "+role)
    if not workers>0 or not schedule:
        raise ValueError("Empty training schedule")
    out.mkdir()
    digest=write(out/"eligibility.tsv",ledger)
    code=subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path(__file__).parent,text=True).strip()
    STATE=data,items,blocks,x,y,gc,out,traditional,modes
    scores=[]
    with get_context("fork").Pool(workers) as pool:
        for i,rec in enumerate(pool.imap(draw,schedule)):
            expected=2*sum(2 if m=="shared" else 1 for m in modes)*2*(4+int(schedule[i][0]<0))
            if len(rec)!=expected:
                raise ValueError("Incomplete fits")
            scores.extend(rec)
            if i%10==0 or i+1==len(schedule):
                print(i+1,len(schedule),len(scores),flush=True)
    save(out,scores,graph=GROUPS,eligibility=digest,model=model,columns=x.shape[1],traditional=traditional,
         modes=modes,workers=workers,source_commit=code,torch=torch.__version__,external=EXTERNAL,
         cohort=COHORT,order_count=20,paired_seed=1600000,**meta)


def fixed_intervals(out,y,blocks,n=10000):
    """Reuse the same group multiplier across directions, assays, methods and orders."""
    from io import BytesIO
    index={v:i for i,v in enumerate(sorted(set(blocks)))}
    ids=np.array([index[b] for b in blocks])
    base={}
    data={}
    for order in ORDERS:
        with ZipFile(out/f"fixed_{order}.zip") as z:
            for sp in SOURCES:
                for arm in ("family","hf_w7_t25"):
                    with np.load(BytesIO(z.read(directory(sp,arm,"shared")+"/predictions.npz"))) as f:
                        for assay in ASSAYS:
                            pred=f[assay+"_selected"].astype(float)
                            for k in ("val","test","zsv"):
                                v=f[k]
                                idx=f["ids"][v]
                                np.testing.assert_array_equal(base.setdefault((sp,k),idx),idx)
                                err=((pred[v]-y[idx][:,select(assay)])**2).mean(1)
                                data.setdefault((sp,assay,arm,k),[]).append(err)
    total=[]
    for sp in SOURCES:
        for assay in ASSAYS:
            m={arm:{k:np.column_stack(data[sp,assay,arm,k]) for k in ("val","test","zsv")}
               for arm in ("family","hf_w7_t25")}
            rng=np.random.default_rng([1558,10000])
            for i in range(0,n,250):
                weights=rng.poisson(1,size=(min(250,n-i),len(index)))
                w={k:weights[:,ids[base[sp,k]]] for k in ("val","test","zsv")}
                for j,(z,ag,g,at) in enumerate(deltas(m,w)):
                    total.append(dict(source=sp,assay=assay,draw=i+j,z=z,absolute=ag,gap=g,absolute_test=at))
    write(out/"fixed_intervals.tsv",total)


def run(root,mapping,out,workers):
    rows,g,x,y=dataset(root,"tissue_mlp")
    schedule=[(-1,k,15520) for k in ORDERS]
    schedule+=[(i,155400+int(np.random.default_rng([i,1558,1]).integers(20)),15520) for i in range(999)]
    run_grid(root,mapping,out,workers,x,y,rows,g,schedule,"tissue_mlp",("shared",),True)
    fixed_intervals(out,y,[r["group"] for r in read_rows(mapping)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",type=int,required=True)
    run(**vars(p.parse_args()))
