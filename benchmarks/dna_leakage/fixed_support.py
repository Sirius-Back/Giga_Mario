"""Match training multiplicities without moving any query relative or shared group."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from fixed_cpu_audit import PREFLIGHT
from fixed_queries import ARMS, DRAWS, ROLES, assignments, ordered
from intergenic_repeats import write
from intervention import verified
from quantitative_grid import locked
from refit_ledger import require
from tissue_rebuild import validate
from zsv import save


def histogram(ids,counts):
    return Counter(counts[i] for i in ids)


def target(original,mandatory):
    """Preserve hashFrag support. Accommodate locked high-copy bins using doubletons."""
    result=original | mandatory
    require(result[0]==original[0],"Locked absences exceed target")
    added=result-original
    for k,n in added.items():
        # Replace k-1 doubletons by one k-fold group and k-2 singletons.
        require(k>=3,"Unsupported locked multiplicity")
        result[2]-=n*(k-1)
        result[1]+=n*(k-2)
    require(not mandatory-result and min(result.values())>=0,"Insufficient movable doubletons")
    require(sum(result.values())==sum(original.values()) and
            sum(result.elements())==sum(original.elements()),"Changed budget")
    return +result


def remap(ids,train,protected,goal,seed):
    """Retain as many group counts as possible, replacing only excess copies in place."""
    ids=set(map(int,ids))
    protected=set(protected)
    counts=Counter(map(int,train))
    require(protected<=ids and counts.keys()<=ids,"Unknown training group")
    locked_counts=histogram(protected,counts)
    require(not locked_counts-goal,"Locked histogram conflict")
    remaining=goal-locked_counts
    rng=np.random.default_rng(seed)
    movable=rng.permutation(sorted(ids-protected))
    changed=[]
    for i in movable:
        k=counts[i]
        if remaining[k]:
            remaining[k]-=1
        else:
            changed.append(i)
    extra=sorted(remaining.elements())
    require(len(extra)==len(changed),"Incorrect support")
    new=counts.copy()
    new.update({i:k-counts[i] for i,k in zip(sorted(changed,key=lambda i:counts[i]),extra)})
    spare=counts-new
    out=np.array(train,copy=True)
    holes=[]
    for j,i in enumerate(out):
        if spare[i]:
            spare[i]-=1
            holes.append(j)
    fill=rng.permutation(sorted((new-counts).elements()))
    require(len(holes)==len(fill),"Changed number of positions")
    if holes:
        out[holes]=fill
    require(histogram(ids,Counter(out))==goal and
            all(a==b for a,b in zip(train,out) if a in protected or b in protected),
            "Failed multiplicity or position check")
    return out


def design(cohort,preflight):
    m,ledger=verified(preflight)
    records=list(assignments(cohort))
    require(m["scores_sha256"]==PREFLIGHT and
            ledger==[{k:str(v) for k,v in tag.items()} for tag,q in records],
            "Unregistered original panel")
    g={(tag["draw"],tag["source"],tag["method"]):(tag,q) for tag,q in records}
    blocks=cohort[2]
    uses=Counter()
    frozen=set()
    for (d,sp,arm),(_,q) in g.items():
        if not d:
            uses.update(blocks[q["train"]])
            for role in ROLES[1:]:
                frozen.update(blocks[q[role]])
    frozen.update(b for b,n in uses.items() if n>1)
    original={r["assignment"] for r in ledger}
    seen=set()
    for draw in DRAWS:
        if draw==0:
            continue
        for j,sp in enumerate(("human","mouse")):
            locks={}
            required=Counter()
            for arm in ARMS:
                base=g[0,sp,arm][1]["train"]
                locks[arm]={int(i) for i in base if blocks[i] in frozen}
                counts=Counter(g[draw,sp,arm][1]["train"])
                required |= histogram(locks[arm],counts)
                if arm==ARMS[0]:
                    reference=histogram(base,counts)
            goal=target(reference,required)
            for k,arm in enumerate(ARMS):
                tag,q=g[draw,sp,arm]
                base=g[0,sp,arm][1]["train"]
                tr=remap(base,q["train"],locks[arm],goal,[1706,draw,j,k])
                matched=dict(q,train=tr)
                exposure=validate(blocks,matched,arm)
                require(all(n==tag[field] for field,n in exposure.items()),"Changed exposure")
                digest=hashlib.sha256(b"".join(ordered(matched[r]) for r in ROLES)).hexdigest()
                reuse=digest==tag["assignment"]
                require(digest not in seen and (reuse or digest not in original),"Repeated allocation")
                seen.add(digest)
                receipt=dict(draw=draw,source=sp,method=arm,assignment=digest,prior=tag["assignment"],
                             reuse=int(reuse),before=tag["unique_train"],after=len(set(tr)),
                             protected=len(locks[arm]),changed=int((tr!=q["train"]).sum()),
                             histogram=",".join(f"{n}={goal[n]}" for n in sorted(goal)),**exposure)
                yield receipt,matched,q["train"],base,locks[arm]


def run(root,mapping,reference,preflight,out):
    cohort=locked(root,mapping,reference)
    scores,positions,pool=[],[],[]
    for tag,q,old,ids,protected in design(cohort,preflight):
        scores.append(tag)
        key={k:tag[k] for k in ("draw","source","method")}
        positions.extend(dict(key,position=j,before=a,after=b) for j,(a,b) in enumerate(zip(old,q["train"])))
        if tag["draw"]==1:
            pool.extend(dict(source=tag["source"],method=tag["method"],index=i,
                             group=cohort[2][i],protected=int(i in protected)) for i in ids)
    require(len(scores)==40 and len(positions)==22000 and len(pool)==2200,"Incomplete control")
    out.mkdir()
    save(out,scores,preflight=PREFLIGHT,positions=write(out/"positions.tsv",positions),
         pool=write(out/"pool.tsv",pool),note="No outcomes used in matching. Draw zero is unchanged.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","mapping","reference","preflight","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
