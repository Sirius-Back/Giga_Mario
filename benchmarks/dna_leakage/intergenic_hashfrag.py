"""Label-free hashFrag coverage of aligned intergenic pairs outside a fixed chain reserve."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from importlib.metadata import version
from pathlib import Path
import subprocess
from types import SimpleNamespace

from intergenic_bridges import MAPPED, read
from intergenic_history import ARCHIVE, CANDIDATES, RC, records, words
from intergenic_repeats import write
from windows import Components
from zsv import save

THRESHOLDS=(25,60)


def priority(value):
    return hashlib.sha256(("DNA-1633/v1/"+str(value)).encode("ascii")).digest()


def split(groups):
    held=set(sorted(set(groups.values()),key=priority)[:65])
    return {i:"reserve" if k in held else "visible" for i,k in groups.items()}


def same_side(index,key,role):
    if index.setdefault(key,role)!=role:
        raise ValueError("Contact across reserve boundary")


def separation(regions,roles,dna):
    markers={}
    intervals=defaultdict(list)
    for i,r in regions.items():
        for key in ("forward","back","coarse_joint"):
            same_side(markers,(key,r[key]),roles[i])
        for sp in ("human","mouse"):
            for name in ("start_"+sp[0],sp+"_pos"):
                intervals[name,r[sp]].append((int(r[name]),i))
            seq=dna[i,sp]
            if len(seq)!=300 or set(seq.upper())-set(b"ACGT"):
                raise ValueError("Incomplete input")
            for word in words(seq):
                same_side(markers,word,roles[i])
    for locus in intervals.values():
        last=None
        for x,i in sorted(locus):
            if last and x-last[0]<300 and roles[i]!=roles[last[1]]:
                raise ValueError("Physical overlap across reserve boundary")
            last=x,i


def prepare(archive,candidates,liver):
    original=read(candidates,CANDIDATES)
    with gzip.open(archive,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE:
            raise ValueError("Unexpected archive")
    selected={int(r["pair"]):r for r in read(liver/"mapped.tsv",MAPPED)
              if r["width"]=="300" and r["coarse_pass"]=="1"}
    regions={i:dict(original[i],**r) for i,r in selected.items()}
    for r in regions.values():
        if any(r[sp]!=r[sp+"_chrom"] or r[sp+"_status"]!="identical" for sp in ("human","mouse")):
            raise ValueError("Missing assembly agreement")
    groups={i:int(r["coarse_joint"]) for i,r in regions.items()}
    roles=split(groups)
    if len(set(groups.values()))!=322 or Counter(roles.values())!={"reserve":703,"visible":2901}:
        raise ValueError("Cohort changed")
    dna={}
    for k,i,sp,c,x,_,s in records(archive):
        if k!="pair":
            break
        if i not in selected:
            continue
        name=sp.decode("ascii")
        j=(len(s)-300)//2
        if c.decode()!=regions[i][name] or x+j!=int(regions[i]["start_"+name[0]]):
            raise ValueError("Mismatched positions")
        dna[i,name]=s[j:j+300]
    separation(regions,roles,dna)
    visible=sorted((i,sp) for i,sp in dna if roles[i]=="visible")
    if len(visible)!=5802:
        raise ValueError("Missing partner")
    allocation=[dict(pair=i,group=groups[i],role=roles[i]) for i in sorted(roles)]
    # Only the visible panel is passed to the grouping procedure.
    return allocation,{key:dna[key] for key in visible},{i:regions[i] for i,sp in visible}


def token(name,n):
    value=name.removesuffix("_Reversed")
    if not value.startswith("s") or not value[1:].isdigit() or int(value[1:])>=n:
        raise ValueError("Unexpected sequence ID")
    return int(value[1:])


def replay(hits,n,cap):
    links={t:Components(range(n)) for t in THRESHOLDS}
    seen=Counter()
    best={}
    strands=Counter()
    with hits.open() as f:
        for line in f:
            q,target,score=line.split()
            a,b=token(q,n),token(target,n)
            if q.endswith("_Reversed"):
                raise ValueError("Unexpected query strand")
            seen[a]+=1
            strands[target.endswith("_Reversed")]+=1
            score=float(score)
            if a//2==b//2 and a!=b:
                best[a//2]=max(best.get(a//2,float("-inf")),score)
            for t in THRESHOLDS:
                if score>=t:
                    links[t].link(a,b)
    if len(seen)!=n or max(seen.values())>cap:
        raise ValueError("Invalid hit counts")
    return links,best,seen,strands


def verify_groups(names,n,graph):
    fwd,rev={},{}
    if not {"s"+str(i) for i in range(n)}<=names.keys():
        raise ValueError("Missing query")
    for name,value in names.items():
        ident=graph.find(token(name,n))
        if fwd.setdefault(ident,value)!=value or rev.setdefault(value,ident)!=ident:
            raise ValueError("Native grouping differs from replay")


def survey(folder,seqs,cap):
    from hashFrag.modules import process_blast_results_module,identify_homologous_groups_module
    folder.mkdir()
    with (folder/"panel.fa").open("x") as f:
        for i,s in enumerate(seqs):
            print(">s"+str(i),s.upper().decode("ascii"),sep="\n",file=f)
    with (folder/"blast.log").open("x") as log:
        subprocess.run(["hashFrag","blastn_module","-f","panel.fa","-w","7","-m",str(cap),
                        "-T","2","-o",".","--blastdb-label","hashFrag"],cwd=folder,
                       check=True,stdout=log,stderr=subprocess.STDOUT)
    raw=folder/"hashFrag.blastn.out"
    hits=folder/"hits.tsv"
    process_blast_results_module.run(SimpleNamespace(blastn_path=str(raw),processed_blastn_path=str(hits),
                                                     reward=1,penalty=-1,gapopen=2,gapextend=1))
    links,best,counts,strands=replay(hits,len(seqs),cap)
    for t in THRESHOLDS:
        target=folder/f"groups{t}.tsv"
        identify_homologous_groups_module.run(SimpleNamespace(hits_path=str(hits),threshold=t,
                                                               output_path=str(target)))
        names={}
        for line in target.read_text().splitlines():
            name,value=line.split()
            if name in names:
                raise ValueError("Duplicate group ID")
            names[name]=value
        verify_groups(names,len(seqs),links[t])
    return links,best,dict(limit=cap,saturated=sum(n==cap for n in counts.values()),
                           maximum=max(counts.values()),forward=strands[False],reverse=strands[True],
                           hits=hashlib.sha256(hits.read_bytes()).hexdigest())


def describe(a,b,rev):
    if rev:
        b=b.upper().translate(RC)[::-1]
    matches=sum(x==y for x,y in zip(a.upper(),b.upper(),strict=True))
    return matches,"lt70" if matches<210 else "70to80" if matches<240 else "ge80"


def run(archive,candidates,liver,out):
    if out.exists():
        raise FileExistsError(out)
    if version("hashFrag")!="1.0.2":
        raise ValueError("Unexpected hashFrag version")
    assignment,dna,regions=prepare(archive,candidates,liver)
    keys=sorted(dna)
    if keys!=[(i,sp) for i in sorted(regions) for sp in ("human","mouse")]:
        raise ValueError("Paired ordering")
    out.mkdir()
    roles=write(out/"reservation.tsv",assignment)
    summary,details,search=[],[],[]
    for cap in (500,2*len(keys)):
        print("Visible inputs",len(keys),"target limit",cap,flush=True)
        links,best,stats=survey(out/f"limit_{cap}",[dna[k] for k in keys],cap)
        search.append(stats)
        for t,g in links.items():
            sizes=Counter(g.find(i) for i in range(len(keys)))
            strata=defaultdict(list)
            for j,i in enumerate(sorted(regions)):
                r=regions[i]
                rev=int(r["reverse"])
                a,b=dna[i,"human"],dna[i,"mouse"]
                matches,band=describe(a,b,rev)
                direct=best.get(j,float("-inf"))>=t
                connected=g.find(2*j)==g.find(2*j+1)
                if direct and not connected:
                    raise ValueError("Direct pair separated")
                masked=int(a!=a.upper() or b!=b.upper())
                rec=dict(limit=cap,threshold=t,pair=i,chain=r["coarse_joint"],matches=matches,band=band,
                         reverse=rev,masked=masked,direct=int(direct),connected=int(connected),
                         human_group=g.find(2*j),mouse_group=g.find(2*j+1))
                details.append(rec)
                for name in ("all",band,"reverse" if rev else "forward","masked" if masked else "clear"):
                    strata[name].append(rec)
            for name,group in sorted(strata.items()):
                summary.append(dict(limit=cap,threshold=t,stratum=name,n=len(group),
                                    direct=sum(x["direct"] for x in group),
                                    linked=sum(x["connected"] for x in group),
                                    missed_chains=len({x["chain"] for x in group if not x["connected"]}),
                                    chains=len({x["chain"] for x in group}),
                                    total_groups=len(sizes),largest_group_inputs=max(sizes.values())))
    save(out,summary,archive=ARCHIVE,candidates=CANDIDATES,mapped=MAPPED,reservation=roles,
         hashfrag=version("hashFrag"),blast=subprocess.check_output(["blastn","-version"],text=True).splitlines()[0],
         search=search,details=write(out/"pairs.tsv",details),
         note="Whole chain reserve outside grouping. Coverage of known alignments only, without assay outcomes.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","candidates","liver","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
