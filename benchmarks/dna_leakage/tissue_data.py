"""Join curated TSS windows and public tissue peak calls without using labels for selection."""
import argparse
from bisect import bisect_left
from collections import defaultdict, Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
from zsv import save

GENOMES={"human":("hg38","GRCh38","dcc3ea27079aa6dc3f9deccd7275e0f8","b079f98248c868e745f9cce1c48b703c"),
         "mouse":("mm10","mm10","fcfcc276799031793a513e2e9c07adad","90f30d85feb198acb33790c921666c70")}
TISSUES=("stomach","lung","kidney","liver")
ASSAYS=("atac","ctcf")
MGI="f824a9b19408052b1f02fc0869e858e51979f1c7b787ffa9085996ae78c424b3"
RC=str.maketrans("ACGT","TGCA")


def check(path,digest,algorithm="md5"):
    with path.open("rb") as f:
        if hashlib.file_digest(f,algorithm).hexdigest()!=digest:
            raise ValueError(f"Digest {path}")


def peaks(path):
    intervals=defaultdict(list)
    with gzip.open(path,"rt") as f:
        for line in f:
            c,a,b,*rest=line.split()
            if len(rest)!=7 or int(b)<=int(a) or int(a)<0:
                raise ValueError("Invalid narrowPeak")
            intervals[c].append((int(a),int(b)))
    idx={}
    for c,v in intervals.items():
        starts,ends=[],[]
        for a,b in sorted(v):
            starts.append(a)
            ends.append(max(ends[-1] if ends else 0,b))
        idx[c]=starts,ends
    return idx,sum(map(len,intervals.values()))


def overlap(idx,c,start,end):
    left,right=idx.get(c,([],[]))
    k=bisect_left(left,end)
    return int(k>0 and right[k-1]>start)


def curated(f,sp):
    chroms={"chr"+str(i) for i in range(1,22 if sp=="human" else 20)}|{"chrX"}
    chosen=defaultdict(list)
    with gzip.open(f,"rt") as h:
        for line in h:
            r=line.rstrip().split("\t")
            _,tx,c,s,a,b=r[:6]
            if c not in chroms or not tx.startswith("NM_") or s not in ("+","-"):
                continue
            tss=int(a) if s=="+" else int(b)-1
            if tss<150:
                continue
            size=sum(int(j)-int(i) for i,j in zip(r[9].strip(",").split(","),r[10].strip(",").split(","),strict=True))
            chosen[r[12]].append((-size,tx,c,tss,s))
    return chosen


def read_tracks(root):
    data={}
    specification=list(csv.DictReader(Path(__file__).with_name("tracks.tsv").open(),delimiter="\t"))
    for r in specification:
        a=json.loads((root/(r["experiment"]+".json")).read_text())
        f,=[v for v in a["files"] if v["accession"]==r["file"]]
        sp=r["species"]
        if (f["status"]!="released" or f["assembly"]!=GENOMES[sp][1] or f["md5sum"]!=r["md5"]
            or f["output_type"]!="IDR thresholded peaks" or f["file_format_type"]!="narrowPeak"
            or a["biosample_ontology"]["term_name"]!=r["tissue"]
            or a["assay_title"]!=("ATAC-seq" if r["assay"]=="atac" else "TF ChIP-seq")
            or (r["assay"]=="ctcf" and a["target"]["label"]!="CTCF")):
            raise ValueError(r["file"])
        path=root/(r["file"]+".bed.gz")
        check(path,r["md5"])
        idx,n=peaks(path)
        key=(sp,r["assay"],r["tissue"])
        if key in data or not n:
            raise ValueError(key)
        data[key]=idx
        r.update(peaks=n,replicates=f["biological_replicates"],sample=a["biosample_summary"])
    if len(data)!=16:
        raise ValueError("Incomplete matrix")
    return data,specification


def run(root,hg38,mgi,out):
    from Bio import SeqIO
    check(mgi,MGI,"sha256")
    groups=defaultdict(lambda:defaultdict(list))
    with mgi.open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            sp={"9606":"human","10090":"mouse"}.get(row["NCBI Taxon ID"])
            if sp:
                groups[row["DB Class Key"]][sp].append(row)
    data,spec=read_tracks(root)
    records=defaultdict(list)
    for sp,(code,assembly,ref,anno) in GENOMES.items():
        path=hg38 if sp=="human" else root/"mm10.2bit"
        db=root/(code+".refseq.gz")
        check(path,ref)
        check(db,anno)
        tx=curated(db,sp)
        genome=SeqIO.to_dict(SeqIO.parse(str(path),"twobit"))
        for k,g in sorted(groups.items()):
            if any(len(g[t])!=1 for t in GENOMES):
                continue
            r=g[sp][0]
            symbol=r["Symbol"]
            allowed=set(r["Nucleotide RefSeq IDs"].split(","))
            cand=[x for x in tx[symbol] if x[1].split(".")[0] in allowed]
            if not cand or len({(x[2],x[4]) for x in cand})>1:
                continue
            _,transcript,c,t,s=min(cand)
            start=t-(150 if s=="+" else 149)
            end=start+300
            dna=str(genome[c].seq[start:end]).upper()
            if len(dna)!=300 or set(dna)-set("ACGT"):
                continue
            if s=="-":
                dna=dna.translate(RC)[::-1]
            y={a+"_"+tissue:overlap(data[sp,a,tissue],c,start,end) for a in ASSAYS for tissue in TISSUES}
            records[k].append(dict(mgi=k,species=sp,symbol=symbol,transcript=transcript,
                                   chrom=c,start=start,strand=s,dna=dna,**y))
    rows=[r for pair in records.values() if len(pair)==2 for r in pair]
    if not rows:
        raise ValueError("Empty cohort")
    out.mkdir()
    save(out,rows,genomes=GENOMES,mgi=MGI,tracks=spec,pairs=len(rows)//2)
    print("Paired families",len(rows)//2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","hg38","mgi","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
