"""Rebuild supervised transfer roles at 2,114 bp, without consulting outcomes."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
from pathlib import Path
from frozen_tissue import COHORT,EXTERNAL,load
from tissue_data import GENOMES,RC,check
from windows import Components
from zsv import save

WIDTH=2114
SHIFT=128
EVAL=("source_val","val","test","zsv")


def region(seq,start,strand,span):
    low=start+150-span//2
    if low<0 or low+span>len(seq):
        return "bounds",""
    text=str(seq[low:low+span]).upper()
    if strand not in ("-","+"):
        raise ValueError("Invalid strand")
    if strand=="-":
        text=text.translate(RC)[::-1]
    return ("ambiguous" if set(text)-set("ACGT") else "resolved"),text


def extract(root,hg38,mm10,out):
    from Bio import SeqIO
    rows,_=load(root)
    out.mkdir()
    with gzip.open(out/"inputs.tsv.gz","xt",newline="") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n")
        for sp,path in (("human",hg38),("mouse",mm10)):
            check(path,GENOMES[sp][2])
            genome=SeqIO.to_dict(SeqIO.parse(str(path),"twobit"))
            for i,r in enumerate(rows):
                if r["species"]!=sp:
                    continue
                status,seq=region(genome[r["chrom"]].seq,int(r["start"]),r["strand"],WIDTH+2*SHIFT)
                if seq and seq[(len(seq)-300)//2:(len(seq)+300)//2]!=r["dna"]:
                    raise ValueError(f"Incorrect center {i}")
                writer.writerow((i,status,seq))


def read(rows,path,shift):
    seq={}
    bad=set()
    with gzip.open(path,"rt") as f:
        for i,state,text in csv.reader(f,delimiter="\t"):
            i=int(i)
            if i in seq or i<0 or i>=len(rows) or state not in {"bounds","ambiguous","resolved"}:
                raise ValueError("Invalid sequence index")
            if state=="bounds":
                if text:
                    raise ValueError("Unexpected bases")
                bad.add(i)
            else:
                if len(text)!=WIDTH+2*SHIFT or (len(set(text)-set("ACGT"))>0)!=(state=="ambiguous"):
                    raise ValueError("Invalid full input")
                start=(len(text)-300)//2
                if text[start:start+300]!=rows[i]["dna"]:
                    raise ValueError("Center sequence mismatch")
                if not shift:
                    text=text[SHIFT:-SHIFT]
                if set(text)-set("ACGT"):
                    bad.add(i)
            seq[i]=text
    if len(seq)!=len(rows):
        raise ValueError("Missing sequence index")
    return seq,bad


def initial(rows,span):
    uf=Components(range(len(rows)))
    seen={}
    last={}
    for i,r in sorted(enumerate(rows),key=lambda p:int(p[1]["start"])):
        for field in ("family","mgi","block"):
            if r[field]:
                uf.link(i,seen.setdefault((field,r[field]),i))
        key=r["species"],r["chrom"]
        x=int(r["start"])
        if key in last and x-last[key][0]<span:
            uf.link(last[key][1],i)
        last[key]=x,i
    return uf


def connect(uf,seq,bad):
    from compara import keys
    seen={}
    for i in sorted(seq):
        if i in bad:
            continue
        for word in keys(seq[i]):
            j=seen.setdefault(word,i)
            if j!=i:
                uf.link(i,j)


def rebuild(uf,bad,g,n_old):
    """Quarantine old contacts in ZSV and mixed evaluation components. Preserve one ID per component."""
    linked={uf.find(i) for i in range(n_old)}
    roles=defaultdict(set)
    for k in EVAL:
        for i in g[k]:
            roles[uf.find(int(i))].add(k)
    historical={int(i) for i in g["zsv"] if uf.find(int(i)) in linked}
    kept={}
    for k in (*EVAL,"pool"):
        chosen={}
        for i in map(int,g[k]):
            if i in bad or i in historical:
                continue
            block=uf.find(i)
            if roles.get(block,set())!=({k} if k!="pool" else set()):
                continue
            chosen.setdefault(block,i)
        kept[k]=list(chosen.values())
    blocks=[uf.find(i) for ids in kept.values() for i in ids]
    if len(blocks)!=len(set(blocks)):
        raise ValueError("Cross-role or repeated component")
    return kept,historical


def run(root,inputs,out):
    import hashlib
    rows,groups=load(root)
    records=[]
    out.mkdir()
    path=inputs/"inputs.tsv.gz"
    with (out/"roles.tsv").open("x",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["shift","stage","source","role","index","component","state"])
        for shift in (0,SHIFT):
            seq,bad=read(rows,path,shift)
            uf=initial(rows,WIDTH+2*shift)
            for stage in ("family_interval","plus_41mer"):
                if stage=="plus_41mer":
                    connect(uf,seq,bad)
                size=Counter(uf.find(i) for i in range(len(rows)))
                for sp,g in groups.items():
                    keep,old=rebuild(uf,bad,g,8500)
                    for role in (*EVAL,"pool"):
                        retained=set(keep[role])
                        statuses=Counter()
                        for i in map(int,g[role]):
                            status=("invalid" if i in bad else "history" if i in old else
                                    "retained" if i in retained else "mixed_or_duplicate")
                            w.writerow((shift,stage,sp,role,i,uf.find(i),status))
                            statuses[status]+=1
                        records.append(dict(shift=shift,stage=stage,source=sp,role=role,
                            original=len(g[role]),retained=len(retained),invalid=statuses["invalid"],
                            history=statuses["history"],mixed_or_duplicate=statuses["mixed_or_duplicate"],
                            components=len(size),largest=max(size.values())))
                print(shift,stage,len(size),max(size.values()),flush=True)
    save(out,records,external=EXTERNAL,cohort=COHORT,width=WIDTH,maximum_shift=SHIFT,
         inputs=hashlib.sha256(path.read_bytes()).hexdigest(),
         note="Within-panel identity and full-flank comparison only. Recompute splitter eligibility before training.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for action,fields,fn in [("extract","root hg38 mm10 out",extract),("audit","root inputs out",run)]:
        q=sub.add_parser(action)
        for key in fields.split():
            q.add_argument("--"+key,type=Path,required=True)
        q.set_defaults(fn=fn)
    opts=vars(p.parse_args())
    del opts["action"]
    opts.pop("fn")(**opts)
