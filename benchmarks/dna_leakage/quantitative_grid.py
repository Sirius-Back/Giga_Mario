"""Lock quantitative transfer roles to the paired 0.12 grid before opening outcomes."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np

from external_fit import ROLES
from frozen_tissue import COHORT, EXTERNAL, RC, load
from intervention import verified
from profile_panel import CHANNELS, DEFINITION, LOCK, roster, sha
from quantitative_fit import ARCHS, BATCH, BP, EPOCHS, MODES, fit
from reciprocal_heads import schedule
from tissue_rebuild import ARMS, GROUPS, SOURCES, allocate, roles, validate
from zsv import save

REFERENCE="a7ac73aa3c35965779f857ed7d75eb939e63b661650fe0361b91cf441260d5d4"


def check_windows(rows,indices):
    """Test full half-open intervals in each assembly and sequence identity across genomes."""
    seen={}
    regions=defaultdict(list)
    for role,idx in indices.items():
        for j in idx:
            r=rows[j]
            s=r["dna"]
            if len(s)!=300 or set(s)-set("ACGT") or int(r["start"])<0 or r["strand"] not in ("+","-"):
                raise ValueError("Invalid 300-base interval")
            key=min(s,s.translate(RC)[::-1])
            if seen.setdefault(key,role)!=role:
                raise ValueError("Identity or reverse complement crosses roles")
            regions[r["species"],r["chrom"]].append((int(r["start"]),role))
    for entries in regions.values():
        entries.sort()
        for (start,role),(other,k) in zip(entries,entries[1:]):
            if role!=k and other<start+300:
                raise ValueError("Full input intervals cross roles")


def locked(root,mapping,reference):
    rows,g=load(root)
    data,items,ledger=roles(rows,g,mapping)
    meta,records=verified(reference)
    if (meta["graph"]!=GROUPS or meta["cohort"]!=COHORT or meta["external"]!=EXTERNAL
            or meta["feature_sha256"]!=REFERENCE or len(records)!=14336):
        raise ValueError("Unexpected baseline")
    lookup={}
    for r in records:
        key=tuple(int(r[k]) for k in ("draw","order","seed"))+(r["source"],r["method"])
        if lookup.setdefault(key,r["assignment"])!=r["assignment"]:
            raise ValueError("Inconsistent baseline assignments")
    if len(lookup)!=20*10+199*8:
        raise ValueError("Incomplete baseline assignments")
    for sp in SOURCES:
        selected={k:data[sp+"_"+k] for k in ROLES[1:]}
        selected["train"]=set().union(*(set(data[sp+"_"+a]) for a in ARMS))
        check_windows(rows,selected)
    return rows,data,np.array([r["block"] for r in items],dtype=object),lookup,meta["scores_sha256"]


def plan(source,slot):
    rows,data,blocks,lookup,_=source
    if not 0<=slot<len(schedule()):
        raise ValueError("Outside paired schedule")
    draw,order,seed=schedule()[slot]
    gc=None if draw>=0 else np.asarray([(r["dna"].count("G")+r["dna"].count("C"))/300 for r in rows])
    plans,strata,singletons=allocate(data,rows,blocks,order,draw,gc)
    checked=[]
    for (sp,arm),q in plans.items():
        counts=validate(blocks,q,arm)
        assignment=hashlib.sha256(b"".join(q[k].astype("<i8").tobytes() for k in ROLES)).hexdigest()
        if lookup[draw,order,seed,sp,arm]!=assignment:
            raise ValueError("Changed ordered role indices")
        tag=dict(slot=slot,draw=draw,order=order,seed=seed,source=sp,method=arm,assignment=assignment,
                 train_n=len(q["train"]),unique_train=len(set(q["train"])),strata=strata,
                 singletons=singletons,**counts)
        checked.append((tag,q))
    return checked


def panel(folder):
    meta,registry=verified(folder)
    if (meta["partial"] or meta["missing"] or meta["source"]!=sha(LOCK) or meta["channels"]!=CHANNELS
            or meta["cohort"]!=COHORT or meta["external"]!=EXTERNAL or meta["definition"]!=DEFINITION):
        raise ValueError("Incomplete or unregistered target series")
    files={r["file"]:r for r in roster()}
    if len(registry)!=len(files) or set(r["file"] for r in registry)!=set(files):
        raise ValueError("Wrong set of libraries")
    for r in registry:
        record=files[r["file"]]
        if any(record[k]!=r[k] for k in ("species","assay","tissue","rep","qc")):
            raise ValueError("Mismatched replicate")
    p=folder/"targets.npz"
    if sha(p)!=meta["target_sha256"]:
        raise ValueError("Corrupt targets")
    with np.load(p,allow_pickle=False) as t:
        np.testing.assert_array_equal(t["ids"],np.arange(9076))
        targets=t["log_rate"],t["shape"],t["ends"]
    level,profile,n=targets
    if (level.shape!=(9076,8) or profile.shape!=(9076,8,60) or n.shape!=level.shape
            or n.dtype.kind not in "iu" or not all(np.isfinite(v).all() and (v>=0).all() for v in targets)
            or not np.array_equal(n>0,level>0) or not np.allclose(profile.sum(-1),n>0,rtol=0,atol=1e-10)):
        raise ValueError("Invalid quantitative outcomes")
    return targets,meta["target_sha256"]


def run(root,mapping,reference,out,*,targets=None,slot=None,arch=None,source=None,method=None):
    if out.exists():
        raise FileExistsError(out)
    cohort=locked(root,mapping,reference)
    provenance=dict(cohort=COHORT,external=EXTERNAL,graph=GROUPS,assignment_source=cohort[-1])
    if targets is None:
        if any(v is not None for v in (slot,arch,source,method)):
            raise ValueError("Preflight accepts no model selections")
        records=[tag for i in range(len(schedule())) for tag,_ in plan(cohort,i)]
        if len(records)!=len(cohort[3]):
            raise ValueError("Schedule coverage mismatch")
        out.mkdir()
        save(out,records,preflight=True,**provenance)
        return
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if arch not in ARCHS or slot is None or source not in SOURCES or method is None:
        raise ValueError("Specify a single locked configuration")
    entries=[(tag,v) for tag,v in plan(cohort,slot) if tag["source"]==source and tag["method"]==method]
    if len(entries)!=1:
        raise ValueError("Ineligible filter")
    tag,q=entries[0]
    outcomes,digest=panel(targets)
    seq=[r["dna"] for r in cohort[0]]
    out.mkdir()
    stats=[]
    batch_id=None
    for mode in MODES:
        folder=out/mode
        started=time.monotonic()
        trace,picks=fit(seq,outcomes,q,mode,arch,tag["seed"],folder)
        state=torch.load(folder/"states.pt",map_location="cpu",weights_only=True)
        if batch_id is None:
            batch_id=state["train_order"]
        if state["train_order"]!=batch_id:
            raise ValueError("Minibatch mismatch")
        checks={k:sha(folder/f) for k,f in (("history","history.tsv"),("predictions","predictions.npz"),
                                            ("state","states.pt"))}
        for row in trace:
            key=row["channel"]+"_"+row["endpoint"]
            if row["epoch"]==EPOCHS or row["epoch"]==picks.get(key):
                stats.append(dict(**tag,mode=mode,epoch=row["epoch"],channel=row["channel"],endpoint=row["endpoint"],
                                  selected=int(row["epoch"]==picks.get(key)),last=int(row["epoch"]==EPOCHS),
                                  selected_available=int(key in picks),val=row["val"],test=row["test"],zsv=row["zsv"],
                                  gap=row["gap"],absolute_gap=row["absolute_gap"],test_gap=row["test_gap"],
                                  selection_skill=row["selection_skill"],pass_skill=row["pass_skill"],**checks))
        print(mode,len(trace),len(picks),round(time.monotonic()-started,2),flush=True)
    save(out,stats,preflight=False,**provenance,targets=digest,arch=arch,bpnet=BP if arch=="bpnet_lite" else None,
         epochs=EPOCHS,batch=BATCH,order_sha=batch_id,torch=torch.__version__,optimizer="AdamW 0.001, wd=0.01")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","mapping","reference","out","targets"):
        p.add_argument("--"+key,type=Path,required=key!="targets")
    p.add_argument("--slot",type=int)
    p.add_argument("--source",choices=SOURCES)
    p.add_argument("--method",choices=(*ARMS,"family_gc"))
    p.add_argument("--arch",choices=ARCHS)
    run(**vars(p.parse_args()))
