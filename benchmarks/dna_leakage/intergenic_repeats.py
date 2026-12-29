"""Localize historical exact matches without reading any response measurements."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from pathlib import Path
import re

from intergenic_history import ARCHIVE, K, RC, records
from intergenic_liver import QUARANTINE
from tissue_data import check
from zsv import save

MAPPED="83fa5c270202ea1f6a6c66971c0a26ca30414780555d73d97e57d22c0b16e71d"
WIDTH=2114
LEFT=907
RIGHT=LEFT+300
PARTS=("all","center","edge","flank")
FLAGS=("hit","clear_query","clear_both","uncertain_mask","simple","complex",
       "one_record","ten_records","extended","extended_clear","extended_clear_rare")


def kmers(raw):
    """Start and strand-independent key. Never skip an offset after an unknown base."""
    seq=raw.upper()
    rev=seq.translate(RC)[::-1]
    end=len(seq)-K
    for m in re.finditer(b"[ACGT]{41,}",seq):
        for j in range(m.start(),m.end()-K+1):
            yield j,min(seq[j:j+K],rev[end-j:end-j+K])


def location(j):
    if LEFT<=j and j+K<=RIGHT:
        return "center"
    if j+K<=LEFT or j>=RIGHT:
        return "flank"
    return "edge"


def extended(raw,j):
    """Return a strand-independent 81-base match candidate, including its mask state."""
    if j<20 or j+K+20>len(raw):
        return None,False
    s=raw[j-20:j+K+20]
    a=s.upper()
    if b"N" in a or re.search(b"[^ACGT]",a):
        return None,False
    return min(a,a.translate(RC)[::-1]),s==a


def lookup(sequences,stream):
    candidates={word for s in sequences for _,word in kmers(s)}
    print("Distinct query words",len(candidates),flush=True)
    freq=Counter()
    unmasked=set()
    unknown=set()
    longer=set()
    longer_clear=set()
    for kind,_,_,_,_,_,s in stream:
        if kind=="pair":
            continue
        seen=set()
        for j,word in kmers(s):
            if word not in candidates:
                continue
            seen.add(word)
            if kind=="v04/windows":
                unknown.add(word)
            elif s[j:j+K].isupper():
                unmasked.add(word)
            extra,clear=extended(s,j)
            if extra is not None:
                longer.add(extra)
                if clear and kind!="v04/windows":
                    longer_clear.add(extra)
        freq.update(seen)
    return freq,unmasked,unknown,longer,longer_clear


def inspect(both,index):
    freq,unmasked,unknown,longer,longer_clear=index
    flags={name:set() for name in PARTS}
    for s in both:
        for j,w in kmers(s):
            n=freq.get(w,0)
            if not n:
                continue
            hits=flags[location(j)]
            hits.add("hit")
            if n==1:
                hits.add("one_record")
            if n>=10:
                hits.add("ten_records")
            if s[j:j+K].isupper():
                hits.add("clear_query")
                if w in unmasked:
                    hits.add("clear_both")
                if w in unknown and w not in unmasked:
                    hits.add("uncertain_mask")
            # A descriptive complexity proxy independent of soft masking.
            hits.add("simple" if len({w[t:t+3] for t in range(K-2)})<=8 else "complex")
            x,clear=extended(s,j)
            if x in longer:
                hits.add("extended")
                if clear and x in longer_clear:
                    hits.add("extended_clear")
                    if n==1:
                        hits.add("extended_clear_rare")
    flags["all"]=set.union(*flags.values())
    return flags


def digest_rows(path,digest):
    check(path,digest,"sha256")
    with path.open() as f:
        yield from csv.DictReader(f,delimiter="\t")


def retained(history,flags,rule,category):
    """Change only the historic word predicate. Keep original pair links and overlap bans."""
    blocked={r[rule] for i,r in history.items()
             if r["overlap"]=="1" or r["ambiguous"]=="1" or category in flags[i]["all"]}
    return {i for i,r in history.items() if r[rule] not in blocked}


def composition(population,seqs,sp,width):
    n=len(population)
    if not n:
        raise ValueError("Empty stratum")
    gc=cpg=masked=0
    for i in population:
        s=seqs[i][sp]
        if width==300:
            s=s[LEFT:RIGHT]
        a=s.upper()
        if len(a)!=width or re.search(b"[^ACGT]",a):
            raise ValueError("Unusable sequence")
        gc+=a.count(b"G")+a.count(b"C")
        cpg+=a.count(b"CG")
        masked+=len(re.findall(b"[acgt]",s))
    return dict(n=n,gc=gc/(n*width),cpg=cpg/(n*(width-1)),masked=masked/(n*width))


def write(path,rows):
    with path.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(archive,history,liver,out):
    if out.exists():
        raise FileExistsError(out)
    with gzip.open(archive,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE:
            raise ValueError("Wrong historic inputs")
    seqs=defaultdict(dict)
    for k,i,sp,_,_,_,s in records(archive):
        if k=="pair" and len(s)==WIDTH:
            seqs[i][sp.decode("ascii")]=s
    rows={(int(r["pair"]),int(r["width"])):r
          for r in digest_rows(history/"quarantine.tsv",QUARANTINE)}
    mapped=[r for r in digest_rows(liver/"mapped.tsv",MAPPED) if int(r["width"])==WIDTH]
    full={i:r for (i,w),r in rows.items() if w==WIDTH}
    if set(full)!=set(seqs) or any(set(pair)!={"human","mouse"} for pair in seqs.values()):
        raise ValueError("Mismatched paired archive")
    index=lookup((s for pair in seqs.values() for s in pair.values()),records(archive))
    print("Distinct matching words",len(index[0]),flush=True)
    by={}
    details=[]
    for i,both in sorted(seqs.items()):
        flags=inspect(both.values(),index)
        for part,width in (("center",300),("all",WIDTH)):
            if int("hit" in flags[part])!=int(rows[i,width]["history"]):
                raise ValueError(f"History replay failed {i} {width}")
        details.append(dict(pair=i,**{p+"_"+k:int(k in flags[p]) for p in PARTS for k in FLAGS}))
        by[i]=flags
    results=[]
    for part in PARTS:
        sets=[f[part] for f in by.values()]
        results.append(dict(region=part,n=len(by),**{k:sum(k in s for s in sets) for k in FLAGS},
                            masked_only=sum("hit" in s and "clear_query" not in s for s in sets),
                            simple_only=sum("hit" in s and "complex" not in s for s in sets)))
    cohorts={"all":set(seqs),"matched":{i for i in by if "hit" in by[i]["all"]},
             "masked_only":{i for i in by if "hit" in by[i]["all"] and "clear_query" not in by[i]["all"]}}
    for rule,key in (("local","keep"),("coarse","keep_coarse")):
        for category in ("hit","clear_query","clear_both"):
            cohorts[rule+"_"+category]=retained(full,by,rule,category)
        if cohorts[rule+"_hit"]!={i for i,r in full.items() if r[key]=="1"}:
            raise ValueError("Historical exclusion replay failed")
        actual={int(r["pair"]) for r in mapped if r[rule+"_pass"]=="1"}
        if not actual<=cohorts[rule+"_hit"]<=cohorts[rule+"_clear_query"]<=cohorts[rule+"_clear_both"]:
            raise ValueError("Invalid nested controls")
        cohorts[rule+"_liver"]=actual
    effects=[dict(panel=p,species=sp,width=w,**composition(ids,seqs,sp,w))
             for p,ids in cohorts.items() for sp in ("human","mouse") for w in (300,WIDTH)]
    out.mkdir()
    save(out,results,archive=ARCHIVE,quarantine=QUARANTINE,mapped=MAPPED,
         composition=write(out/"composition.tsv",effects),contacts=write(out/"contacts.tsv",details),
         unique_words=len(index[0]),center_without_flank=sum("hit" in f["center"] and
         "hit" not in f["flank"] for f in by.values()),
         flank_only=sum("hit" in f["flank"] and "hit" not in f["center"]|f["edge"] for f in by.values()),
         note="Soft mask and 3-mer diversity are separate proxies. Regional counts overlap. "
              "Frequency counts historical records, not independent loci. The strict graph stays fixed.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","history","liver","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
