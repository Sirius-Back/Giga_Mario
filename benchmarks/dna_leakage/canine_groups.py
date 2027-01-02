"""Conservative component counts for reciprocal 300 bp windows, without reading assays."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import zlib

from canine_map import SPECIES
from canine_references import BUILDS
from canine_reverse import digest
from canine_windows import AXES, BANDS, COMP, SIDES, match_runs
from intergenic_repeats import kmers, write
from intervention import verified
from refit_ledger import require
from synteny_capacity import WIDTH
from windows import Components
from zsv import save


def candidates(pairs,parents):
    for i,(r,p) in enumerate(zip(pairs,parents,strict=True)):
        require(i==int(p["row"]) and all(p[k]==r[k] for k in ("width","band","reciprocal")),
                "Different input ledgers")
        if int(r["width"])!=WIDTH or r["reciprocal"]!="1":continue
        require(r["dog_paf"]==r["cat_paf"]==r["primary"]==r["unique_maf"]=="1"
                and p["coherent"] in ("0","1") and r["band"] in BANDS,"Invalid reciprocal window")
        yield dict(row=i,dog=r["dog"],dog_start=int(r["dog_start"]),cat=r["cat"],
                   cat_start=int(r["cat_start"]),reverse=int(r["reverse"]),matches=int(r["matches"]),
                   band=r["band"],parent=int(p["parent"]),coherent=int(p["coherent"]))


def placements(rows,stream):
    """Recover the line number of every accepted PAF placement as an additional link."""
    by_axis=defaultdict(list)
    for i,r in enumerate(rows):by_axis[r["cat"]].append((r["cat_start"],i))
    for group in by_axis.values():group.sort()
    assigned=set()
    for n,line in enumerate(stream,1):
        f=line.rstrip().split("\t")
        if f[0] not in by_axis or "tp:A:P" not in f[12:]:continue
        candidates=by_axis[f[0]]
        rev=int(f[4]=="-")
        for a,b,y in match_runs(f):
            if b-a<WIDTH:continue
            j=bisect_left(candidates,(a,))
            while j<len(candidates) and candidates[j][0]+WIDTH<=b:
                x,i=candidates[j]
                r=rows[i]
                start=y+(b-x-WIDTH if rev else x-a)
                require(i not in assigned and (r["dog"],r["dog_start"],r["reverse"])==(f[5],start,rev),
                        "Ambiguous or changed placement")
                r["placement"]=n
                assigned.add(i)
                j+=1
    require(len(assigned)==len(rows),"Missing placement")


def sequences(rows,path,side):
    pending=defaultdict(list)
    for r in rows:pending[r[side]].append(r)
    def finish(c,seq):
        for r in pending.pop(c,[]):
            x=r[side+"_start"]
            dna=bytes(seq[x:x+WIDTH]).upper()
            require(len(dna)==WIDTH and not dna.strip(b"ACGT"),"Noncanonical reference window")
            r[side+"_dna"]=dna
    name=None
    seq=bytearray()
    with gzip.open(path,"rb") as f:
        for line in f:
            if line.startswith(b">"):
                finish(name,seq)
                name=line[1:].split(None,1)[0].decode()
                seq=bytearray()
            elif name in pending:seq.extend(line.strip())
    finish(name,seq)
    require(not pending,"Unseen chromosome")


def words(rows,graph,parts):
    # The checksum only distributes the memory load. Equality uses all 41 bases.
    for bucket in range(parts):
        seen={}
        for i,r in enumerate(rows):
            for side in SIDES:
                for _,word in kmers(r[side+"_dna"]):
                    if parts>1 and zlib.crc32(word)%parts!=bucket:continue
                    other=seen.setdefault(word,i)
                    if other!=i:graph.link(i,other)


def report(rows,graph,stage):
    bad={graph.find(i) for i,r in enumerate(rows) if not r["coherent"]}
    for i,r in enumerate(rows):
        r[stage]=graph.find(i)
        r[stage+"_ok"]=int(r[stage] not in bad)
    for band in ("all",*BANDS):
        cohort=[r for r in rows if band=="all" or r["band"]==band]
        counts=Counter(r[stage] for r in cohort if r[stage+"_ok"])
        yield dict(stage=stage,band=band,pairs=len(cohort),components=len({r[stage] for r in cohort}),
                   retained=sum(counts.values()),groups=len(counts),largest=max(counts.values(),default=0),
                   singletons=sum(v==1 for v in counts.values()))


def analyze(rows):
    graph=Components(range(len(rows)))
    for side in SIDES:
        last={}
        for i in sorted(range(len(rows)),key=lambda i:rows[i][side+"_start"]):
            c,x=rows[i][side],rows[i][side+"_start"]
            if c in last and x<last[c][0]+WIDTH:graph.link(i,last[c][1])
            last[c]=(x,i)
    stats=list(report(rows,graph,"interval"))
    for source,stage in (("parent","chain"),("placement","alignment")):
        owner={}
        for i,r in enumerate(rows):graph.link(i,owner.setdefault(r[source],i))
        stats.extend(report(rows,graph,stage))
    words(rows,graph,1+len(rows)//12000)
    stats.extend(report(rows,graph,"word41"))
    return stats


def run(axes,refs,back,paired,parents,recount,out):
    a,_=verified(axes)
    p,_=verified(paired)
    m,stats=verified(parents)
    b,_=verified(back)
    path=back/"cat_to_dog.paf.gz"
    independent=json.loads(recount.read_text())
    require(not out.exists() and m["commit"].startswith("88531ca") and
            m["axes"]==a["scores_sha256"]==b["axes"]==AXES and
            m["paired"]==p["scores_sha256"] and p["back"]==b["scores_sha256"] and
            m["scores_sha256"]==independent["scores_sha256"] and independent["cells"]==48 and
            m["ledger"]==independent["ledger"]==digest(parents/"parents.tsv") and
            digest(paired/"positions.tsv")==p["positions"] and digest(path)==b["sha256"],
            "Unexpected inputs or unverified parents")
    with (paired/"positions.tsv").open() as f,(parents/"parents.tsv").open() as g:
        rows=list(candidates(csv.DictReader(f,delimiter="\t"),csv.DictReader(g,delimiter="\t")))
    total,=(r for r in stats if r["width"]==str(WIDTH) and r["band"]=="all" and r["stage"]=="reciprocal")
    require(len(rows)==int(total["windows"]) and sum(1-r["coherent"] for r in rows)==int(total["unresolved"])
            and len({r["parent"] for r in rows if r["coherent"]})==int(total["chains"]),"Wrong totals")
    if rows:
        with gzip.open(path,"rt") as f:placements(rows,f)
        for side,sp,(build,_) in zip(SIDES,SPECIES,BUILDS,strict=True):
            fa=refs/sp/f"{sp.capitalize()}.{build}.dna.toplevel.fa.gz"
            require(digest(fa)==a["reference_hashes"][fa.name],"Changed FASTA")
            sequences(rows,fa,side)
        for r in rows:
            cat=r["cat_dna"]
            if r["reverse"]:cat=cat.translate(COMP)[::-1]
            require(sum(x==y for x,y in zip(r["dog_dna"],cat,strict=True))==r["matches"],"Different identity")
    results=analyze(rows)
    for r in rows:
        del r["dog_dna"],r["cat_dna"]
    out.mkdir()
    save(out,results,parents=m["scores_sha256"],paired=p["scores_sha256"],recount=digest(recount),
         ledger=write(out/"groups.tsv",rows) if rows else None,
         note="Cumulative links on reciprocal pairs. Exclude whole unresolved components. No family independence claim.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("axes","refs","back","paired","parents","recount","out"):p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
