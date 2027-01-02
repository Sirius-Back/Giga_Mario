"""Join K562 reporter activity to released ENCODE4 enrichment tracks."""
import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from intervention import verified
from k562_map import inserts,MPRA,HG
from zsv import save

TRACKS={
    "chip":("ENCSR000AKO","ENCFF979PWH","4a1da9d7819bc622c27cd60950d28abb"),
    "chip_alt":("ENCSR000EGM","ENCFF682MFJ","85d87e61e8bf715abadd94b89adfc9ce"),
    "atac":("ENCSR868FGK","ENCFF019IPA","789ad06d20cc5f1516e5efb38efdf355"),
    "atac_alt":("ENCSR868FGK","ENCFF656ZKM","748eb13c0d3644f8c4dec6ff29b03bb1")}


def old_loci(root):
    spans=defaultdict(list)
    genes=set()
    digests={}
    for run,key in (("20261228_v03/compara","locus"),("20261228_v03/fish","locus"),
                    ("20261228_v04/rna","locus"),("20261228_v04/promoters","promoter_locus")):
        m,rows=verified(root/run)
        digests[run]=m["scores_sha256"]
        for r in rows:
            if r["species"]=="homo_sapiens":
                _,assembly,c,i,j,_=r[key].split(":")
                if assembly!="GRCh38":
                    raise ValueError("Assembly mismatch")
                spans["chr"+c].append((int(i)-1,int(j)))
                genes.add(r["gene"].split(".")[0])
    index={}
    for c,q in spans.items():
        starts,ends=zip(*sorted(q))
        index[c]=starts,np.maximum.accumulate(ends)
    return index,genes,digests


def overlap(index,c,i,width=200):
    starts,ends=index.get(c,([],[]))
    k=bisect_right(starts,i+width-1)
    return k>0 and ends[k-1]>i


def track(root,tr):
    import pyBigWig
    exp,tag,digest=tr
    meta=json.loads((root/(exp+".json")).read_text())
    f,=[r for r in meta["files"] if r["accession"]==tag]
    if (f["md5sum"]!=digest or f["status"]!="released" or f["assembly"]!="GRCh38"
        or f["output_type"]!="fold change over control" or not any(a["status"]=="released" for a in f["analyses"])):
        raise ValueError(tag)
    path=root/(tag+".bigWig")
    with path.open("rb") as h:
        if hashlib.file_digest(h,"md5").hexdigest()!=digest:
            raise ValueError(tag+" checksum")
    return pyBigWig.open(str(path))


def run(root,out):
    meta,locations=verified(root/"map")
    if meta["mpra"]!=MPRA or meta["hg38"]!=HG or len(locations)!=meta["unique"]:
        raise ValueError("Mapping mismatch")
    mpra=root/"input/legnet/datasets/original/K562_averaged.tsv"
    lib=inserts(mpra)
    index,genes,previous=old_loci(root.parent)
    drop=Counter()
    keep=[]
    for r in locations:
        c,i,k=r["chrom"],int(r["start"]),r["id"]
        if c=="chr22" or k in genes or overlap(index,c,i):
            drop["old"]+=1
            continue
        if r["strand"] not in ("+","-") or len(lib[k])!=200:
            raise ValueError(k)
        keep.append(r|dict(dna=lib[k].decode()))
    if len(keep)<6000:
        raise ValueError(f"Insufficient clean inserts {len(keep)}")
    subset=keep[:min(16000,len(keep))]
    expr={}
    with mpra.open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["rev"]=="0":
                expr[r["seq_id"]]=float(r["mean_value"])
    for r in subset:
        r["mpra"]=expr[r["id"]]
    if not np.isfinite([r["mpra"] for r in subset]).all():
        raise ValueError("Missing MPRA")
    signals={}
    missing={}
    for tag,tr in TRACKS.items():
        with track(root/"input",tr) as bw:
            profile=np.empty((len(subset),100),np.float32)
            for j in sorted(range(len(subset)),key=lambda j:(subset[j]["chrom"],int(subset[j]["start"]))):
                r=subset[j]
                i=int(r["start"])+50
                y=np.asarray(bw.values(r["chrom"],i,i+100),np.float32)
                profile[j]=y if r["strand"]=="+" else y[::-1]
            missing[tag]=int(np.isnan(profile).sum())
            if np.isinf(profile).any() or np.nanmin(profile)<0:
                raise ValueError(tag)
            signals[tag]=np.nan_to_num(profile)
            print(tag,missing[tag],flush=True)
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"profiles.npz",ids=[r["id"] for r in subset],**signals)
    save(out,subset,mapped=meta["scores_sha256"],previous=previous,rejected=dict(drop),included=len(subset),
         tracks=TRACKS,missing=missing,profiles=hashlib.sha256((out/"profiles.npz").read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
