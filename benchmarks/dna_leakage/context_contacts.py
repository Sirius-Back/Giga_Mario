"""Separate direct exact matches from transitive component exclusions."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
from pathlib import Path
from context_roles import SHIFT,WIDTH,read,initial
from frozen_tissue import COHORT,EXTERNAL,load
from intervention import verified
from tissue_data import RC
from zsv import save


def words(s,k):
    if k<1 or k>len(s):
        raise ValueError("Invalid match length")
    rc=s.translate(RC)[::-1]
    return {min(s[j:j+k],rc[len(s)-k-j:len(s)-j]) for j in range(len(s)-k+1)}


def direct(seq,old,ext,k):
    """Count distinct old windows per canonical word, deduplicating within a window."""
    shared=dict.fromkeys((w for i in ext for w in words(seq[i],k)),0)
    for i in old:
        for w in words(seq[i],k):
            if w in shared:
                shared[w]+=1
    return {i:max(shared[w] for w in words(seq[i],k)) for i in ext}


def classify(counts,historical):
    if any(n>0 and i not in historical for i,n in counts.items()):
        raise ValueError("Direct match outside historical quarantine")
    grouped=Counter()
    for i,n in counts.items():
        state=("direct" if n else "indirect" if i in historical else "no_history")
        grouped[state]+=1
        grouped["frequent"]+=int(n>=10)
    return {k:grouped[k] for k in ("direct","indirect","no_history","frequent")}


def run(root,inputs,roles,out):
    rows,groups=load(root)
    m,totals=verified(roles)
    path=inputs/"inputs.tsv.gz"
    if (m["inputs"]!=hashlib.sha256(path.read_bytes()).hexdigest() or
        (m["external"],m["cohort"],m["width"],m["maximum_shift"])!=(EXTERNAL,COHORT,WIDTH,SHIFT)):
        raise ValueError("Input mismatch")
    with (roles/"roles.tsv").open() as f:
        audit=[r for r in csv.DictReader(f,delimiter="\t") if r["role"]=="zsv" and r["stage"]=="plus_41mer"]
    result=[]
    for shift in (0,SHIFT):
        seq,bad=read(rows,path,shift)
        old=set(range(8500))-bad
        ext=set(range(8500,len(rows)))-bad
        if set.union(*(set(map(int,g["zsv"])) for g in groups.values()))-bad!=ext:
            raise ValueError("Wrong queries")
        uf=initial(rows,WIDTH+2*shift)
        prior={uf.find(i) for i in range(8500)}
        if any(uf.find(i) in prior for i in ext):
            raise ValueError("Historical quarantine already active before word matching")
        counts={}
        for k in (41,81,151):
            counts[k]=direct(seq,old,ext,k)
            print(shift,k,sum(v>0 for v in counts[k].values()),flush=True)
        for sp,g in groups.items():
            r=[r for r in audit if r["source"]==sp and int(r["shift"])==shift]
            if len(r)!=len(g["zsv"]) or set(int(v["index"]) for v in r)!=set(g["zsv"]):
                raise ValueError("Query identity mismatch")
            hist={int(v["index"]) for v in r if v["state"]=="history"}
            expected,=[v for v in totals if v["source"]==sp and v["stage"]=="plus_41mer"
                        and v["role"]=="zsv" and int(v["shift"])==shift]
            if len(hist)!=int(expected["history"]):
                raise ValueError("Inconsistent history counts")
            ids=set(g["zsv"])-bad
            if any(not (counts[41][i]>=counts[81][i]>=counts[151][i]) for i in ids):
                raise ValueError("Match length nesting")
            stats=classify({i:counts[41][i] for i in ids},hist)
            result.append(dict(source=sp,shift=shift,total=len(r),valid=len(ids),historical=len(hist),
                               **stats,match81=sum(counts[81][i]>0 for i in ids),
                               match151=sum(counts[151][i]>0 for i in ids)))
    out.mkdir()
    save(out,result,cohort=COHORT,external=EXTERNAL,role_summary=m["scores_sha256"],
         role_data=hashlib.sha256((roles/"roles.tsv").read_bytes()).hexdigest(),
         note="Direct implies a contiguous exact match on either strand to one prior panel window. Frequent means ten or more prior windows for at least one 41-mer. No outcomes used.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","inputs","roles","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(**vars(parser.parse_args()))
