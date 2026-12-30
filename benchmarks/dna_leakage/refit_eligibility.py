"""Recount the original 20 refits with an external-outcome-free eligibility rule."""
import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path

KEY=("source","assay","tissue","arch","endpoint","slot")
METRICS=("zsv","absolute_gap","absolute_test_gap")
STOPS=("selected","common","last")
DIGESTS={"gate1635/pairs.tsv":"b32e3a87e6b457772fddc9676fb09175be2ddc3b2b230320552c8c1e6dfe57da",
         "paired_summary/draws.tsv":"f34531c7e4ffe97bbc8925c019f23e833f52421b1e415c8829a630b48845fc97"}


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def read(base,name):
    f=base/name
    require(hashlib.sha256(f.read_bytes()).hexdigest()==DIGESTS[name],"Unexpected input "+name)
    with f.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle,delimiter="\t"))


def eligible(row):
    require(int(row["balanced"])==(float(row["difference"])<=.05),"Changed tolerance")
    return all(int(row[k])==1 for k in ("train","source_val","val","test","balanced"))


def protection(single,shared):
    reduction=[]
    for field in METRICS:
        diff=abs(float(single["delta_"+field]))-abs(float(shared["delta_"+field]))
        require(all(abs(diff-float(r["magnitude_delta_"+field]))<1e-12 for r in (single,shared)),
                "Duplicated interaction changed")
        reduction.append(diff>0)
    preserved=all(float(shared[k])<=float(single[k]) for k in ("hf_zsv","family_zsv"))
    return all(reduction[:2]),all(reduction),all(reduction) and preserved


def primary(r):
    return ((r["source"],r["assay"]) in (("mouse","atac"),("human","ctcf"))
            and (r["endpoint"]!="binary" or r["tissue"]=="macro"))


def recount(base):
    gates={}
    for r in read(base,"gate1635/pairs.tsv"):
        if primary(r):
            key=tuple(r[k] for k in KEY)+tuple(r[k] for k in ("stage","axis","condition"))
            require(key not in gates,"Repeated gate")
            gates[key]=(eligible(r),bool(int(r["zsv"])))
    groups=defaultdict(dict)
    for r in read(base,"paired_summary/draws.tsv"):
        if r["stratum"]!="all" or not primary(r):
            continue
        key=tuple(r[k] for k in KEY)
        cell=r["stage"],r["mode"]
        require(cell not in groups[key] and int(r["estimable"])==1,"Repeated or missing estimate")
        groups[key][cell]=r
    require(len(groups)==720 and len(gates)==8640,"Incomplete primary grid")
    pairs,quartets=[],[]
    for key,block in sorted(groups.items()):
        tag=dict(zip(KEY,key))
        modes=(tag["assay"],"shared")
        require(set(block)=={(s,m) for s in STOPS for m in modes},"Missing stopping rule")
        for mode in modes:
            rows=[block[s,mode] for s in STOPS]
            checks=[gates[key+(s,"filter",mode)] for s in STOPS]
            for (match,ext),r in zip(checks,rows):
                require(int(r["full_output_matched"])==(match and ext),"Historical match disagreement")
                for k in METRICS:
                    require(abs(float(r["hf_"+k])-float(r["family_"+k])-float(r["delta_"+k]))<1e-12,
                            "Incorrect filter difference")
            gains=[all(float(r["delta_"+k])>0 for r in rows) for k in METRICS]
            pairs.append(dict(tag,mode=mode,legacy=int(all(a and b for a,b in checks)),
                              matched=int(all(a for a,b in checks)),two=int(all(gains[:2])),three=int(all(gains))))
        for stage in STOPS:
            a,b=[block[stage,m] for m in modes]
            filters=[gates[key+(stage,"filter",m)] for m in modes]
            supervision=[gates[key+(stage,"mode",m)] for m in ("hf_w7_t25","family")]
            old=all(v and e for v,e in filters+supervision)
            require(all(old==int(r["all_matched"]) for r in (a,b)),"Original quartet mismatch")
            both,three,safe=protection(a,b)
            quartets.append(dict(tag,stage=stage,legacy=int(old),filters=int(all(v for v,e in filters)),
                                 modes=int(all(v for v,e in supervision)),
                                 matched=int(all(v for v,e in filters+supervision)),
                                 two=int(both),three=int(three),protected=int(safe)))
    return pairs,quartets


def run(base,out):
    pairs,quartets=recount(base)
    out.mkdir()
    for name,rows in (("pairs",pairs),("quartets",quartets)):
        with (out/(name+".tsv")).open("x",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
