"""Sample one paired locus per component. Reserve previously unseen external families."""
import argparse
from collections import defaultdict,Counter
from pathlib import Path
import gzip
import random

from compara import fetch,relations,keys
from expanded import NEW
from rna_panel import SOURCE
from nine_species import COHORT,PAST
from intervention import verified
from windows import Components
from zsv import save

INPUT="9e5fc972b73a8b0699ae911004d8df365f3ebe122df263962f668b867ff34547"


def symbols(paths):
    by=defaultdict(set)
    for sp,code in (("homo_sapiens","human"),("mus_musculus","mouse")):
        with gzip.open(paths[sp,"pep"],"rt") as f:
            for line in f:
                if not line.startswith(">"):
                    continue
                args=dict(t.split(":",1) for t in line.split() if t.startswith(("gene:","gene_symbol:")))
                if "gene_symbol" in args:
                    by[code,args["gene_symbol"]].add(args["gene"].split(".")[0])
    return {k:next(iter(v)) for k,v in by.items() if len(v)==1}


def blocks(rows):
    # Components include transitive connections through records not sampled later.
    uf=Components([r["mgi"] for r in rows])
    last,seen,first={},{},{}
    for r in sorted(rows,key=lambda a:(a["species"],a["chrom"],int(a["start"]))):
        k=r["mgi"]
        c=r["species"],r["chrom"]
        x=int(r["start"])
        if c in last and x-last[c][0]<1300:
            uf.link(last[c][1],k)
        last[c]=(x,k)
        uf.link(k,first.setdefault(r["family"],k))
        for word in keys(r["dna"]):
            uf.link(k,seen.setdefault(word,k))
    return uf


def catalog(root):
    base,rows=verified(root/"tissue")
    if base["scores_sha256"]!=INPUT:
        raise ValueError("Unexpected tissue snapshot")
    old,mid,last=[root.parent/("20261228_v0"+str(i)) for i in (3,4,5)]
    a,_=fetch(old/"ensembl113",False,SOURCE)
    b,_=fetch(mid/"outgroups",False,NEW)
    c,_=fetch(last/"vertebrates",False,COHORT)
    graph,edges=relations(a|b|c,SOURCE|NEW|COHORT)
    names=symbols(a)
    oldgenes=defaultdict(set)
    prior={}
    for name,digest in {**PAST,"nine":"6b40d8791834dc0a51cacbb9f98117bfb9d189d0390531ecac1f95996661ea15"}.items():
        meta,prev=verified((old if name in ("compara","fish") else last if name=="nine" else mid)/name)
        if meta["scores_sha256"]!=digest:
            raise ValueError(name)
        prior[name]=digest
        for r in prev:
            oldgenes[graph.find(r["gene"].split(".")[0])].add(name)
    pairs=defaultdict(list)
    for r in rows:
        gene=names.get((r["species"],r["symbol"]))
        if gene in graph.parent:
            pairs[r["mgi"]].append(dict(r,gene=gene,family=graph.find(gene)))
    orth={tuple(sorted(g for g,p in pair)) for pair,v in edges.items() if v[0]=="ortholog"}
    accepted={k:v for k,v in pairs.items() if len(v)==2 and len({r["species"] for r in v})==2
              and tuple(sorted(r["gene"] for r in v)) in orth}
    meta,library=verified(last/"assays")
    prior["k562"]=meta["scores_sha256"]
    return accepted,oldgenes,prior,library


def contacts(flat,oldgenes,library):
    loc=defaultdict(list)
    words=set()
    for r in library:
        loc[r["chrom"]].append(int(r["start"]))
        words.update(keys(r["dna"]))
    from bisect import bisect_left
    for v in loc.values():
        v.sort()
    for r in flat:
        x=int(r["start"])
        v=loc[r["chrom"]] if r["species"]=="human" else []
        reasons=set(oldgenes.get(r["family"],()))
        if bisect_left(v,x+300)>bisect_left(v,x-199):
            reasons.add("k562_interval")
        if words.intersection(keys(r["dna"])):
            reasons.add("k562_word")
        yield r,reasons


def run(root,out):
    accepted,oldgenes,prior,library=catalog(root)
    flat=[r for pair in accepted.values() for r in pair]
    uf=blocks(flat)
    history={uf.find(r["mgi"]) for r,reasons in contacts(flat,oldgenes,library) if reasons}
    rng=random.Random(1519)
    ids=sorted(accepted)
    rng.shuffle(ids)
    reps={}
    for i in ids:
        reps.setdefault(uf.find(i),i)
    new=[i for k,i in reps.items() if k not in history]
    n=850
    print("pairs, components, new, panel",len(accepted),len(reps),len(new),n,flush=True)
    if len(new)<300 or len(reps)<5*n:
        raise ValueError("Insufficient independent panels")
    z=new[:300]
    used=set(z)
    pool=[i for i in reps.values() if i not in used]
    rng.shuffle(pool)
    result=[]
    for j in range(5):
        d=n-60
        zz=z[j*60:(j+1)*60]
        other=pool[j*d:(j+1)*d]
        for k,i in enumerate(zz+other):
            role=("zsv" if k<60 else "val" if k<145 else "test" if k<230
                  else "support" if k<5*n//10 else "reserve" if k<7*n//10 else "source")
            for r in sorted(accepted[i],key=lambda r:r["species"]):
                result.append(dict(panel=j,role=role,block=uf.find(i),past=int(uf.find(i) in history),**r))
    if (len(result)!=10*n or len(set(r["block"] for r in result))!=5*n or
        any(r["past"] and r["role"]=="zsv" for r in result)):
        raise ValueError("Quarantine failed")
    out.mkdir()
    save(out,result,seed=1519,source=INPUT,prior=prior,eligible=len(accepted),components=len(reps),
         unused=len(new),size=n,role_counts=dict(Counter(r["role"] for r in result)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
