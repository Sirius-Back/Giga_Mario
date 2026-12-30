"""Replay each S68 role and separate within-draw pairing from between-draw variation."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import numpy as np
from zsv import save

LEDGER="7216a382f15414f3b408326f702bc5365f67dda1b9a2fb918643b873ac9f9e89"
ROLES=("train","source_val","val","test","zsv")


def ordered(ids):
    return np.asarray(ids,dtype="<i8").tobytes()


def fingerprint(ids):
    return hashlib.sha256(ordered(ids)).hexdigest()


def describe(indices,original,blocks):
    """Allow omission and repeated positions but no new records or groups."""
    seen=Counter(map(int,indices))
    if len(set(original))!=len(original) or len({blocks[i] for i in original})!=len(original):
        raise ValueError("Reference role must contain distinct components")
    if len(indices)!=len(original) or not set(seen)<=set(original):
        raise ValueError("Changed role or population")
    return dict(n=len(indices),unique=len(seen),omitted=len(original)-len(seen),
                repeated=sum(v>1 for v in seen.values()),maximum=max(seen.values()),
                effective=len(indices)**2/sum(v*v for v in seen.values()),
                ordered=fingerprint(indices),support=fingerprint(sorted(seen)),
                reference=fingerprint(original))


def record_slot(plans,base,blocks,ledger):
    frequencies={}
    queries={}
    result=[]
    for tag,q in plans:
        sp,method,slot=tag["source"],tag["method"],tag["slot"]
        ref=ledger[sp,method,slot]
        if any(str(value)!=ref[key] for key,value in tag.items()):
            raise ValueError("Ledger fields differ")
        raw=b"".join(ordered(q[k]) for k in ROLES)
        if hashlib.sha256(raw).hexdigest()!=ref["assignment"]:
            raise ValueError("Assignment digest differs")
        for role in ROLES:
            ids=q[role]
            original=base[sp,method][role]
            info=describe(ids,original,blocks)
            if role!="train" and queries.setdefault((sp,role),info)!=info:
                raise ValueError("Unpaired evaluation queries")
            counts=Counter(map(int,ids))
            for i in original:
                value=counts[int(i)]
                if frequencies.setdefault(blocks[i],value)!=value:
                    raise ValueError("Inconsistent component multiplicity")
            result.append(dict(slot=slot,source=sp,method=method,role=role,
                               assignment=ref["assignment"],**info))
    return result


def index_ledger(rows,verify):
    # The series verifier works with integer slots. The assignment comparison
    # below still requires an exact replay of all original serialized fields.
    verify([dict(r,slot=int(r["slot"])) for r in rows])
    return {(r["source"],r["method"],int(r["slot"])):r for r in rows}


def run(root,mapping,reference,ledger,out):
    from quantitative_grid import locked,plan
    from tissue_rebuild import allocate
    from refit_ledger import verify_series,SLOTS
    if out.exists():
        raise FileExistsError(out)
    path=ledger/"scores.tsv"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=LEDGER:
        raise ValueError("Wrong S68 ledger")
    with path.open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    tags=index_ledger(rows,verify_series)
    cohort=locked(root,mapping,reference)
    entries,data,blocks=cohort[:3]
    records=[]
    for slot in SLOTS:
        plans=plan(cohort,slot)
        order,={tag["order"] for tag,_ in plans}
        base,_,_=allocate(data,entries,blocks,order,-1)
        records.extend(record_slot(plans,base,blocks,tags))
    if len(records)!=len(tags)*len(ROLES):
        raise ValueError("Incomplete roles")
    out.mkdir()
    save(out,records,ledger=LEDGER,assignment_source=cohort[-1],
         note="Resampled all roles. Within a draw and direction, evaluation queries coincide across policies. "
              "Effective size is descriptive inverse weight concentration, not independent families.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","ledger","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
