"""Publish aggregate attrition counts for the locked reciprocal panel. No assay data."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from intergenic_bridges import read
from intergenic_history import ARCHIVE
from intervention import verified
from rodent_primate_projection import PANEL, TARGETS, CHAINS
from zsv import save

PROJECTION="ff26c501e02a0bae90c4bde59f068ebcd137ca58c71850bac7d8149281a84d42"


def counts(pairs,tracks):
    parent={}
    for i,(p,t) in enumerate(zip(pairs,tracks,strict=True)):
        if int(p["pair"])!=i or int(t["pair"])!=i or parent.setdefault(p["joint"],t["group"])!=t["group"]:
            raise ValueError("Different query order or divided parent group")
    if not parent:
        raise ValueError("Empty inventory")
    for step in ("individual","parent","projected"):
        members=defaultdict(list)
        for i,(p,t) in enumerate(zip(pairs,tracks)):
            g={"individual":i,"parent":p["joint"],"projected":t["group"]}[step]
            members[g].append(t)
        for sp in (*TARGETS,"union"):
            assemblies=TARGETS if sp=="union" else (sp,)
            sizes=Counter()
            groups=Counter()
            for items in members.values():
                contact=any(int(r[k+"_contact"]) for r in items for k in assemblies)
                unknown=any(r[k]!="complete" for r in items for k in assemblies)
                status={(True,True):"both",(False,True):"uncertain",(True,False):"contact",
                        (False,False):"clear"}[contact,unknown]
                sizes[status]+=len(items)
                groups[status]+=1
                if sp=="union" and step=="projected":
                    for r in items:
                        if (int(r["history_group"])!=contact or int(r["uncertain_group"])!=unknown or
                                int(r["coordinate_pass"])!=(status=="clear")):
                            raise ValueError("Changed propagation of exclusions")
            yield dict(step=step,assembly=sp,groups=len(members),pairs=len(tracks),
                       **{f"{k}_{unit}":v[k] for unit,v in (("groups",groups),("pairs",sizes))
                          for k in ("both","contact","uncertain","clear")})


def run(intervals,projection,out):
    info,_=verified(intervals)
    m,_=verified(projection)
    if (info["candidates"]!=PANEL or m["candidates"]!=PANEL or m["details"]!=PROJECTION or
            m["chains"]!=dict(CHAINS.values()) or m["history"]!=ARCHIVE):
        raise ValueError("Different cohort or projection")
    pairs=read(intervals/"candidates.tsv",PANEL)
    tracks=read(projection/"pairs.tsv",PROJECTION)
    data=list(counts(pairs,tracks))
    final=data[-1]
    if final["clear_groups"]!=m["passing_groups"] or final["clear_pairs"]!=m["passing_pairs"]:
        raise ValueError("Changed coordinate totals")
    out.mkdir(parents=True,exist_ok=False)
    save(out,data,geometry=PANEL,projection=PROJECTION,history=ARCHIVE,
         note="Individual and parent counts only diagnose attrition. No allocation or outcomes.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("intervals","projection","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
