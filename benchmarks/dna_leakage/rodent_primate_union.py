"""Join the two independent historical screens before ranking any intergenic group."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from intergenic_bridges import read
from intergenic_history import ARCHIVE
from intergenic_repeats import write
from intervention import verified
from rodent_primate_projection import PANEL, CHAINS, TARGETS, summary
from rodent_primate_sequence import BANDS, GENOMES, summarize
from windows import Components
from zsv import save

MINIMA=dict(calibration=100,stopping=150,validation=300,test=300,train=550)
REASONS=("invalid_sequence","shared_word","uncertain_map","prior_overlap")


def capacity(sizes):
    """Necessary bounds without drawing the reserve or allocating a single group."""
    sizes=sorted(sizes,reverse=True)
    if any(n<1 for n in sizes):
        raise ValueError("Empty group")
    visible=len(sizes)*4//5
    small=(visible+9)//10
    large=(3*visible+19)//20
    counts=dict(calibration=small,stopping=small,validation=large,test=large,
                train=max(0,visible-2*(small+large)))
    bounds=[]
    for n in range(1,len(counts)+1):
        for roles in combinations(counts,n):
            slots=sum(counts[k] for k in roles)
            need=sum(max(MINIMA[k],counts[k]) for k in roles)
            maximum=sum(sizes[:max(0,slots)])
            bounds.append(dict(roles="+".join(roles),slots=slots,minimum=need,maximum=maximum,
                               possible=int(all(counts[k]>=20 for k in roles) and maximum>=need)))
    return counts,bounds


def check_groups(rows,panel):
    seen={}
    for i,(r,p) in enumerate(zip(rows,panel,strict=True)):
        g=r["group"]
        j=int(p["joint"])
        if (r["pair"]!=i or int(p["pair"])!=i or not 0<=g<=i or rows[g]["group"]!=g
                or seen.setdefault(j,g)!=g):
            raise ValueError("Invalid pair, group or split parent component")


def reconcile(panel,seq,coords):
    if not panel:
        raise ValueError("Empty input panel")
    for data in (seq,coords):
        check_groups(data,panel)
    graph=Components(range(len(panel)))
    for i,(a,b,p) in enumerate(zip(seq,coords,panel)):
        if a["joint"]!=int(p["joint"]) or a["reverse"]!=int(p["reverse"]):
            raise ValueError("Inconsistent sequence metadata")
        m=a["matches"]
        band="invalid" if m==-1 else "lt70" if m<210 else "70to80" if m<240 else "ge80"
        if m not in range(-1,301) or a["band"]!=band:
            raise ValueError("Bad identity band")
        graph.link(i,a["group"])
        graph.link(i,b["group"])

    flags=defaultdict(set)
    invalid={r["group"] for r in seq if r["matches"]==-1}
    uncertain={r["group"] for r in coords if any(r[k]!="complete" for k in TARGETS)}
    history={r["group"] for r in coords if any(r[k+"_contact"] for k in TARGETS)}
    sources={}
    for i,(a,b) in enumerate(zip(seq,coords)):
        g,h=a["group"],b["group"]
        if sources.setdefault(g,a["historical_sources"])!=a["historical_sources"]:
            raise ValueError("Inconsistent word contact")
        states=(g in invalid,bool(sources[g]),h in uncertain,h in history)
        if ((a["ambiguous_group"],a["historical_group"],b["uncertain_group"],b["history_group"])!=states
                or a["retained"]!=(not any(states[:2])) or b["coordinate_pass"]!=(not any(states[2:]))):
            raise ValueError("Inconsistent exclusion")
        flags[graph.find(i)].update(k for k,on in zip(REASONS,states) if on)
    result=[]
    for i,(a,b) in enumerate(zip(seq,coords)):
        g=graph.find(i)
        naive=a["retained"] and b["coordinate_pass"]
        result.append(dict(pair=i,group=g,band=a["band"],both=int(naive),
                           additional=int(naive and bool(flags[g])),eligible=int(not flags[g]),
                           **{k:int(k in flags[g]) for k in REASONS}))
    return result


def strata(rows):
    for stage in ("initial","both","additional","eligible"):
        chosen=[r for r in rows if stage=="initial" or r[stage]]
        bands=defaultdict(set)
        for r in chosen:
            bands[r["group"]].add(r["band"])
        for band in ("all",*BANDS):
            part=[r for r in chosen if band=="all" or r["band"]==band]
            counts=Counter(r["group"] for r in part)
            yield dict(stage=stage,band=band,pairs=len(part),groups=len(counts),
                       largest=max(counts.values(),default=0),mixed=sum(len(bands[g])>1 for g in counts),
                       **{k:sum(r[k] for r in part) for k in REASONS})


def details(path,scores,meta,fields,regenerate):
    rows=read(path/"pairs.tsv",meta["details"])
    for r in rows:
        for k in fields:
            r[k]=int(r[k])
    if [{k:str(v) for k,v in s.items()} for s in regenerate(rows)]!=scores:
        raise ValueError("Upstream totals differ from pair records")
    return rows


def run(intervals,sequence,projection,out):
    if out.exists():
        raise FileExistsError(out)
    info,_=verified(intervals)
    s,scores=verified(sequence)
    p,stats=verified(projection)
    if (info["candidates"]!=PANEL or s["coordinates"]!=PANEL or p["candidates"]!=PANEL
            or s["history"]!=ARCHIVE or p["history"]!=ARCHIVE or s["inventory"]["pair"]!=13888
            or s["references"]!=GENOMES or p["chains"]!=dict(CHAINS.values())):
        raise ValueError("Different panel, mappings or historical archive")
    panel=read(intervals/"candidates.tsv",PANEL)
    seq=details(sequence,scores,s,("pair","joint","reverse","matches","group","ambiguous_group",
                                   "historical_group","retained"),summarize)
    coords=details(projection,stats,p,("pair","group","uncertain_group","history_group",
                                      "coordinate_pass",*(k+"_contact" for k in TARGETS)),summary)
    for r in coords:
        if any(r[k] not in ("complete","ambiguous","partial","missing") or
               r[k+"_contact"] not in (0,1) for k in TARGETS):
            raise ValueError("Unknown placement")
    rows=reconcile(panel,seq,coords)
    counts=Counter(r["group"] for r in rows if r["eligible"])
    slots,bounds=capacity(counts.values())
    out.mkdir()
    save(out,list(strata(rows)),panel=PANEL,history=ARCHIVE,sequence=s["details"],projection=p["details"],
         details=write(out/"pairs.tsv",rows),bounds=write(out/"bounds.tsv",bounds),slots=slots,
         reserve=(len(counts)+4)//5,necessary_conditions=all(b["possible"] for b in bounds),
         note="Optimistic size bounds only. No roles assigned. Overlapping exclusion reasons.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("intervals","sequence","projection","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
