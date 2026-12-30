"""Audit fixed NT comparisons on three prespecified source scales. No training."""
import csv
from collections import defaultdict
from pathlib import Path
import hashlib
import json

DRAWS="f34531c7e4ffe97bbc8925c019f23e833f52421b1e415c8829a630b48845fc97"
SCALE="f8b885668571483646272d9dd2eb80d090512a69761bee3f45d66994078ed760"
OLD="e5d44fc05ce81de4ae4b12b25b01dd678d5cf10227ac9b74eed3bc23c7b54817"
KEY=("source","assay","tissue","arch","slot","stage","mode")
ARMS=("hf","family")
SCALES=("original","pooled","calibrated")
METRICS=("zsv","absolute_gap","absolute_test_gap")


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def read(path,digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,"Changed "+path.name)
    with path.open(encoding="utf-8") as f:
        yield from csv.DictReader(f,delimiter="\t")


def key(r):
    return tuple(r[k] for k in KEY)


def skills(r,scale):
    h,f=float(r["null_hf"]),float(r["null_family"])
    reference={"original":(h,f),"pooled":((h+f)/2,)*2,"calibrated":(float(r["null_cal"]),)*2}
    value={arm:1-float(r["loss_"+arm])/n for arm,n in zip(ARMS,reference[scale])}
    require(abs(value["hf"]-value["family"]-float(r[scale]))<1e-10,"Inconsistent skill difference")
    return value


def comparison(r,d,extra):
    result={k:r[k] for k in KEY}
    for scale in SCALES:
        s=skills(r,scale)
        for arm in ARMS:
            result[scale+"_"+arm]=s[arm]
            if scale=="original":
                require(abs(s[arm]-float(d[arm+"_selection_skill"]))<1e-10,"Skill mismatch")
        result[scale]=int(int(r["learned"]) and extra and abs(s["hf"]-s["family"])<=.05)
    result["learned"]=int(r["learned"])
    result["net"]=int(extra)
    result["intersection"]=int(all(result[s] for s in SCALES))
    for arm in ARMS:
        z=float(d[arm+"_zsv"])
        result[arm+"_zsv"]=z
        for role,g in (("val","gap"),("test","test_gap")):
            value=z-float(d[arm+"_"+role])
            require(abs(value-float(d[arm+"_"+g]))<1e-10,"Incorrect signed gap")
            result[arm+"_"+g]=value
            result[arm+"_absolute_"+g]=abs(value)
    for k in METRICS:
        result[k]=result["hf_"+k]-result["family_"+k]
    result["two"]=int(result["zsv"]>0 and result["absolute_gap"]>0)
    result["three"]=int(result["two"] and result["absolute_test_gap"]>0)
    return result


def four(a,b):
    require(key(a)[:-1]==key(b)[:-1] and a["mode"]==a["assay"] and b["mode"]=="shared","Mismatched modes")
    result={k:a[k] for k in KEY[:-1]}
    for scale in SCALES:
        dist=max(abs(a[scale+"_"+x]-b[scale+"_"+x]) for x in ARMS)
        result[scale+"_filters"]=int(a[scale] and b[scale])
        result[scale+"_distance"]=dist
        result[scale]=int(result[scale+"_filters"] and dist<=.05)
    result["intersection"]=int(all(result[s] for s in SCALES))
    for k in METRICS:
        result["reduction_"+k]=abs(a[k])-abs(b[k])
    result["stable"]=int(all(result["reduction_"+k]>0 for k in METRICS))
    result["preserved"]=int(all(b[x+"_zsv"]<=a[x+"_zsv"] for x in ARMS))
    result["protected"]=result["stable"]*result["preserved"]
    return result


def audit(root,reference):
    base=root/"data"
    draws={key(r):r for r in read(base/"paired_summary/draws.tsv",DRAWS)
           if r["endpoint"]=="binary" and r["stratum"]=="all"}
    old={key(r):r for r in read(root/"pairing_filters20.tsv",OLD) if r["endpoint"]=="binary"}
    require(len(draws)==3520 and len(old)==2560,"Incomplete score panel")
    net=defaultdict(dict)
    for i in range(20,40):
        p=base/f"pairing1664_{i}"
        m=json.loads((p/"manifest.json").read_text())
        for r in read(p/"scores.tsv",m["scores_sha256"]):
            if r["endpoint"]!="binary" or r["part"]!="all" or r["role"]=="zsv":
                continue
            k=key(r)
            arm={"hf_w7_t25":"hf","family":"family"}[r["method"]]
            role=r["role"]
            require((arm,role) not in net[k] and int(r["slot"])==i and role in ("val","test"),
                    "Duplicated net check")
            loss=float(r["observed"])
            require(abs(loss-float(draws[k][arm+"_"+role]))<1e-10,"Different queries")
            net[k][arm,role]=float(r["constant"])-loss>1e-10
    pairs={}
    for r in read(reference,SCALE):
        k=key(r)
        require(k not in pairs and k in draws,"Missing or duplicate reference")
        macro=r["tissue"]=="macro"
        require(macro or len(net[k])==4,"Missing individual test")
        a=comparison(r,draws[k],macro or all(net[k].values()))
        if not macro:
            require(a["original"]==int(old[k]["with_net"]) and a["three"]==int(old[k]["all_three"]),
                    "Changed original check")
        pairs[k]=a
    require(len(pairs)==3520,"Missing comparisons")
    quads=[four(a,pairs[(*k[:-1],"shared")]) for k,a in pairs.items() if k[-1]!="shared"]
    require(len(quads)==1760,"Incomplete quartets")
    return list(pairs.values()),quads


def summarize(rows,quartet=False):
    panels=defaultdict(dict)
    fields=("source","assay","tissue","arch")
    for r in rows:
        k=tuple(r[i] for i in fields)
        trial=r["slot"],r.get("mode","both")
        stage=r["stage"]
        by=panels[k].setdefault(trial,{})
        require(stage not in by,"Duplicate comparison")
        by[stage]=r
    for k,by in sorted(panels.items()):
        stops=["selected","last"]+(["common"] if k[2]=="macro" else [])
        require(len(by)==(20 if quartet else 40) and all(set(x)==set(stops) for x in by.values()),"Missing stops")
        for stage in [*stops,"all"]:
            use=stops if stage=="all" else [stage]
            flags=["protected"] if quartet else ["two","three"]
            for scale in (*SCALES,"intersection"):
                chosen=[x for x in by.values() if all(x[t][scale] for t in use)]
                line=dict(zip(fields,k),stage=stage,scale=scale,n=len(by),eligible=len(chosen))
                for flag in flags:
                    line[flag]=sum(all(x[t][flag] for t in use) for x in chosen)
                yield line


def save(path,rows):
    with path.open("x",encoding="utf-8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def run(root,reference,out):
    pairs,quads=audit(root,reference)
    out.mkdir()
    for name,data in (("pairs",pairs),("quartets",quads)):
        save(out/(name+".tsv"),data)
        save(out/(name+"_summary.tsv"),list(summarize(data,name=="quartets")))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","reference","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(**vars(parser.parse_args()))
