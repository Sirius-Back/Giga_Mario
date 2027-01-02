"""Cross head start and training-only resampling at fixed S68 query exposure."""
import argparse
from collections import defaultdict, Counter
import hashlib
from pathlib import Path

import numpy as np

from profile_panel import sha
from quantitative_fit import BATCH, EPOCHS, MODES, fit
from quantitative_grid import locked, panel, plan
from role_resampling import ROLES, fingerprint, ordered
from tissue_rebuild import validate
from zsv import save

ARMS=("hf_w7_t25","family")
INITIAL=(15520,164001)
ORDER=15520
DRAWS=range(11)


def resample_fixed(blocks,base,draw):
    """Freeze every block appearing in any non-training role, in either direction."""
    if draw not in DRAWS:
        raise ValueError("Unregistered sample")
    frozen=set()
    membership=defaultdict(list)
    for k,q in base.items():
        for role in ROLES:
            ids=[blocks[i] for i in q[role]]
            if len(set(ids))!=len(ids):
                raise ValueError("Repeated original component")
            if role!="train":
                frozen.update(ids)
            else:
                for b in ids:
                    membership[b].append(k)
    strata=defaultdict(list)
    for b in sorted(membership):
        if b not in frozen:
            strata[tuple(sorted(membership[b]))].append(b)
    rng=np.random.default_rng([1640,draw])
    multiplicity=Counter({b:1 for b in membership})
    if draw:
        for key in sorted(strata):
            group=strata[key]
            counts=np.bincount(rng.integers(len(group),size=len(group)),minlength=len(group))
            for b,n in zip(group,counts):
                multiplicity[b]=int(n)
    result={}
    for k,q in base.items():
        train=np.asarray(q["train"])
        updated=np.repeat(train,[multiplicity[blocks[i]] for i in train])
        if len(train)!=len(updated):
            raise ValueError("Changed budget")
        def exposed(ids):
            return Counter(blocks[i] for i in ids if blocks[i] in frozen)
        if exposed(train)!=exposed(updated):
            raise ValueError("Changed exposure")
        result[k]=dict(q,train=updated)
    return result


def assignments(cohort):
    blocks=cohort[2]
    base={(t["source"],t["method"]):q for t,q in plan(cohort,0) if t["method"] in ARMS}
    if len(base)!=4:
        raise ValueError("Incomplete fixed panel")
    seen=set()
    queries={}
    for draw in DRAWS:
        for (sp,method),q in sorted(resample_fixed(blocks,base,draw).items()):
            counts=validate(blocks,q,method)
            digest=hashlib.sha256(b"".join(ordered(q[k]) for k in ROLES)).hexdigest()
            if digest in seen:
                raise ValueError("Duplicate training allocation")
            seen.add(digest)
            roles={k:fingerprint(q[k]) for k in ROLES[1:]}
            if queries.setdefault(sp,roles)!=roles:
                raise ValueError("Unpaired query roles")
            tag=dict(draw=draw,source=sp,method=method,assignment=digest,
                     unique_train=len(set(q["train"])),**counts,**roles)
            yield tag,q


def expected_order():
    rng=np.random.default_rng([ORDER,1548])
    return hashlib.sha256(b"".join(ordered(rng.permutation(550)) for _ in range(EPOCHS))).hexdigest()


def run(root,mapping,reference,out,targets=None,draw=None,preflight=None):
    if out.exists():
        raise FileExistsError(out)
    cohort=locked(root,mapping,reference)
    entries=list(assignments(cohort))
    common=dict(reference=cohort[-1],epochs=EPOCHS,batch=BATCH,batch_seed=ORDER,
                initial=list(INITIAL),train_order=expected_order())
    if targets is None and draw is None and preflight is None:
        out.mkdir()
        save(out,[t for t,q in entries],**common)
        return
    if targets is None or draw not in DRAWS or preflight is None:
        raise ValueError("Specify targets, preflight and draw together")
    from intervention import verified
    import torch
    manifest,records=verified(preflight)
    if (any(manifest[k]!=v for k,v in common.items()) or
            records!=[{k:str(v) for k,v in t.items()} for t,q in entries]):
        raise ValueError("Unexpected preflight")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    outcomes,digest=panel(targets)
    seq=[r["dna"] for r in cohort[0]]
    out.mkdir()
    results=[]
    for tag,q in entries:
        if tag["draw"]!=draw:
            continue
        for start in INITIAL:
            for mode in MODES:
                name=f'{tag["source"]}_{tag["method"]}_{start}_{mode}'
                path=out/name
                traces,chosen=fit(seq,outcomes,q,mode,"bpnet_lite",ORDER,path,initial_seed=start)
                state=torch.load(path/"states.pt",map_location="cpu",weights_only=True)
                if (state["train_order"]!=common["train_order"] or state["initial_seed"]!=start
                        or state["seed"]!=ORDER or state["chosen"]!=chosen):
                    raise ValueError("Training receipt mismatch")
                expected=16 if mode=="shared" else 8
                if len(traces)!=expected*EPOCHS or len(chosen)!=expected:
                    raise ValueError("Missing channel or stop")
                results.append(dict(tag,folder=name,start=start,mode=mode,history=sha(path/"history.tsv"),
                                    predictions=sha(path/"predictions.npz"),state=sha(path/"states.pt")))
    if len(results)!=24:
        raise ValueError("Incomplete draw")
    save(out,results,**common,targets=digest,preflight=manifest["scores_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","out","targets","preflight"):
        p.add_argument("--"+name,type=Path,required=name not in ("targets","preflight"))
    p.add_argument("--draw",type=int)
    run(**vars(p.parse_args()))
