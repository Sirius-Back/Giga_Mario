"""Center one window per continuous dog/cat span, then check reciprocal placement."""
import argparse
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path

from canine_map import AUTOSOMES, NONBASE, SPECIES, WIDTHS, intervals, parse, stream
from canine_references import BUILDS
from canine_reverse import BINARY, FLAGS, OP, digest, validate
from intergenic_repeats import write
from intervention import verified
from refit_ledger import require
from synteny_capacity import BUFFER
from zsv import save

AXES="bae6b79682117648754f415505ac9bf377c01af7541be511e64611b3aaf8e764"
ARCHIVE="1cfa58b7dffb0c32aebd0f380a3184fa3676f28a6ff3cb0576e01a6f4aa2c4dd"
SIDES=("dog","cat")
BANDS=("lt70","70to80","ge80")
COMP=bytes.maketrans(b"ACGT",b"TGCA")


def band(matches,width):
    require(0<=matches<=width and width>0,"Invalid match count")
    return BANDS[int(10*matches>=7*width)+int(10*matches>=8*width)]


def interval(row,offset,width):
    _,_,start,size,minus,total=row
    require(0<=offset<=size-width,"Outside MAF row")
    return total-start-offset-width if minus else start+offset


def windows(pair,widths=WIDTHS):
    x,y=pair[0][1],pair[1][1]
    if min(row[3] for row in pair)<min(widths):
        return
    prev=0
    gaps=[0,0]
    for lo,hi in intervals(x,y,NONBASE):
        if hi-lo<min(widths):
            continue
        for i,row in enumerate(pair):
            gaps[i]+=row[1].count(b"-",prev,lo)
        prev=hi
        for w in widths:
            if hi-lo<w:continue
            # Odd slack goes on the right of the forward dog coordinate.
            left=lo+(hi-lo-w+int(pair[0][4]))//2
            seq=[r[1][left:left+w].upper() for r in pair]
            matches=sum(a==b for a,b in zip(*seq,strict=True))
            result=dict(width=w,band=band(matches,w),matches=matches,reverse=int(pair[0][4]!=pair[1][4]))
            for side,r,g,s in zip(SIDES,pair,gaps,seq,strict=True):
                result[side]=r[0]
                result[side+"_start"]=interval(r,left-g,w)
                result[side+"_dna"]=s.translate(COMP)[::-1] if r[4] else s
            yield result


def overlaps(index,x,w,pad=0):
    starts,ends=index
    return bisect_left(starts,x+w+pad)-bisect_right(ends,x-pad)


def endpoints():
    return array("q"),array("q")


def add(index,c,lo,hi):
    index[c][0].append(lo)
    index[c][1].append(hi)


def sort_index(index):
    for k,v in index.items():
        index[k]=tuple(array("q",sorted(a)) for a in v)


def transcripts(path,chroms):
    index=defaultdict(endpoints)
    with gzip.open(path,"rt") as f:
        for line in f:
            if line.startswith("#"):continue
            r=line.split("\t")
            if r[0] in chroms and r[2]=="transcript":
                add(index,r[0],int(r[3])-1,int(r[4]))
    require(set(index)==chroms,"Missing annotation")
    sort_index(index)
    return index


def verify_bases(path,rows,side):
    pending=defaultdict(list)
    for r in rows:pending[r[side]].append(r)
    with gzip.open(path,"rb") as f:
        name=None
        seq=bytearray()
        def verify():
            for r in pending.pop(name,[]):
                x=r[side+"_start"]
                require(seq[x:x+r["width"]].upper()==r.pop(side+"_dna"),"FASTA mismatch")
        for line in f:
            if line.startswith(b">"):
                verify()
                name=line[1:].split(None,1)[0].decode()
                seq=bytearray()
            elif name in pending:
                seq.extend(line.strip())
        verify()
    require(not pending,"Unseen FASTA chromosome")


def profile(rows,fields):
    result=[]
    for w in WIDTHS:
        for b in BANDS:
            group=[r for r in rows if r["width"]==w and r["band"]==b]
            result.append(dict(width=w,band=b,spans=len(group),**{k:sum(r[k] for r in group) for k in fields}))
    return result


def direct(archive,refs,axes,out):
    info,table=verified(axes)
    require(not out.exists() and info["scores_sha256"]==AXES and digest(archive)==ARCHIVE,
            "Unexpected archive, axes or output")
    sizes={(r["species"],r["chrom"]):int(r["bases"]) for r in table}
    before=len(sizes)
    indexes=[defaultdict(endpoints) for _ in SIDES]
    rows=[]
    blocks=0
    for i,data in enumerate(stream(archive),1):
        for pair in parse(data,sizes,coordinates=True):
            blocks+=1
            for index,r,chroms in zip(indexes,pair,AUTOSOMES):
                if r[0] in chroms:
                    x=interval(r,0,r[3])
                    add(index,r[0],x,x+r[3])
            if all(r[0] in cs for r,cs in zip(pair,AUTOSOMES)):
                rows.extend(windows(pair))
        if i%1000==0:print(i,blocks,len(rows),flush=True)
    require(len(sizes)==before and blocks==2231328 and
            Counter(r["width"] for r in rows)==dict(zip(WIDTHS,(258155,296,2))),"Changed MAF population")
    for sp,side,build,chroms,index in zip(SPECIES,SIDES,BUILDS,AUTOSOMES,indexes):
        sort_index(index)
        base=sp.capitalize()+"."+build[0]
        fa,gtf=[refs/sp/(base+ext) for ext in (".dna.toplevel.fa.gz",".113.gtf.gz")]
        for path in (fa,gtf):
            require(info["reference_hashes"][path.name]==digest(path),"Changed FASTA or GTF")
        verify_bases(fa,rows,side)
        genes=transcripts(gtf,chroms)
        for r in rows:
            x,c,w=r[side+"_start"],r[side],r["width"]
            r[side+"_clear"]=int(overlaps(genes[c],x,w,BUFFER)==0)
            r[side+"_hits"]=overlaps(index[c],x,w)
            require(r[side+"_hits"]>0,"Lost original placement")
    for r in rows:
        r["intergenic"]=r["dog_clear"]*r["cat_clear"]
        r["unique_maf"]=int(r["intergenic"] and r["dog_hits"]==r["cat_hits"]==1)
    out.mkdir()
    ledger=write(out/"positions.tsv",rows)
    save(out,profile(rows,["dog_clear","cat_clear","intergenic","unique_maf"]),
         axes=AXES,archive=ARCHIVE,positions=ledger,buffer=BUFFER,
         note="One central window per canonical span per width. Multiple MAF contacts excluded on either axis.")


def match_runs(fields):
    """Emit zero-based cat intervals and the leftmost dog coordinate for M operations."""
    reverse=fields[4]=="-"
    q=int(fields[3] if reverse else fields[2])
    t=int(fields[7])
    cg,=(v[5:] for v in fields[12:] if v.startswith("cg:Z:"))
    for m in OP.finditer(cg):
        n=int(m[1])
        if m[2]=="M":
            yield (q-n,q,t) if reverse else (q,q+n,t)
        if m[2]!="D":q+=-n if reverse else n
        if m[2]!="I":t+=n
    require(q==int(fields[2] if reverse else fields[3]) and t==int(fields[8]),"PAF endpoint mismatch")


def assign(fields,kind,queries):
    q=fields[0]
    if q not in queries:return
    starts,items=queries[q]
    reverse=int(fields[4]=="-")
    for left,right,target in match_runs(fields):
        if right-left<min(WIDTHS):continue
        lo=bisect_left(starts,left)
        hi=bisect_right(starts,right-min(WIDTHS))
        for r in items[lo:hi]:
            x,w=r["cat_start"],r["width"]
            if x+w>right:continue
            expected=target+(right-x-w if reverse else x-left)
            if (r["dog"],r["reverse"],r["dog_start"])==(fields[5],reverse,expected):
                r["agree"]+=1
                r["primary"]+=int(kind=="P")


def reverse(axes,forward,back,out):
    meta,inventory=verified(axes)
    m,summary=verified(forward)
    b,records=verified(back)
    path=back/"cat_to_dog.paf.gz"
    require(not out.exists() and meta["scores_sha256"]==m["axes"]==b["axes"]==AXES and
            m["archive"]==ARCHIVE and digest(forward/"positions.tsv")==m["positions"] and
            b["binary"]==BINARY and tuple(b["flags"])==FLAGS and digest(path)==b["sha256"],
            "Mismatched placement inputs")
    sizes=[{r["chrom"]:int(r["bases"]) for r in inventory if r["species"]==sp} for sp in SPECIES]
    queries=defaultdict(list)
    rows=[]
    with (forward/"positions.tsv").open() as f:
        for record in csv.DictReader(f,delimiter="\t"):
            r={k:v if k in ("dog","cat","band") else int(v) for k,v in record.items()}
            rows.append(r)
            r.update(agree=0,primary=0)
            if r["unique_maf"]:queries[r["cat"]].append(r)
    for c,items in queries.items():
        items.sort(key=lambda r:r["cat_start"])
        queries[c]=([r["cat_start"] for r in items],items)
    indexes=[defaultdict(endpoints) for _ in SIDES]
    counts=Counter()
    with gzip.open(path,"rt") as f:
        for line in f:
            kind,strand=validate(line,sizes[1],sizes[0])
            counts[kind,strand]+=1
            fields=line.rstrip().split("\t")
            add(indexes[0],fields[5],int(fields[7]),int(fields[8]))
            add(indexes[1],fields[0],int(fields[2]),int(fields[3]))
            assign(fields,kind,queries)
    require(counts=={(r["kind"],r["strand"]):int(r["records"]) for r in records},"PAF totals changed")
    for index in indexes:sort_index(index)
    for r in rows:
        for index,side in zip(indexes,SIDES):
            r[side+"_paf"]=overlaps(index[r[side]],r[side+"_start"],r["width"])
        r["contact"]=int(r["unique_maf"] and r["cat_paf"]>0)
        r["placed"]=int(r["agree"]>0)
        r["reciprocal"]=int(r["agree"]==r["primary"]==r["cat_paf"]==r["dog_paf"]==1)
    result=profile(rows,["intergenic","unique_maf","contact","placed","reciprocal"])
    require(all(all(str(r[k])==s[k] for k in ("width","band","spans","intergenic","unique_maf"))
                for r,s in zip(result,summary,strict=True)),"Changed denominator")
    out.mkdir()
    save(out,result,positions=write(out/"positions.tsv",rows),forward=m["scores_sha256"],
         back=b["scores_sha256"],note="Conservative positional agreement. No family or independence claim.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True)
    for func,fields in ((direct,"archive refs axes out"),(reverse,"axes forward back out")):
        cmd=sub.add_parser(func.__name__)
        cmd.set_defaults(func=func)
        for k in fields.split():cmd.add_argument(k,type=Path)
    args=vars(p.parse_args())
    args.pop("func")(**args)
