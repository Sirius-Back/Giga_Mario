"""Trace public alignment files to the exact peak analyses and summarize held windows."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from frozen_tissue import COHORT, EXTERNAL, load
from tissue_data import ASSAYS, TISSUES, GENOMES, check
from zsv import save

HERE=Path(__file__).parent
LOCK=HERE/"profile_inputs.tsv"


def alignments(t, experiment):
    if experiment["accession"] != t["experiment"]:
        raise ValueError("Wrong assay accession")
    files={f["accession"]:f for f in experiment["files"]}
    peak=files[t["file"]]
    assembly=GENOMES[t["species"]][1]
    if peak["md5sum"]!=t["md5"] or peak["assembly"]!=assembly or peak["status"]!="released":
        raise ValueError("Incorrect peak parent")
    parents=[files[i.split("/")[2]] for i in peak["derived_from"] if i.split("/")[2] in files]
    hits=[f for f in parents if f["output_type"]=="alignments"]
    seen=set()
    for f in sorted(hits,key=lambda x:x["accession"]):
        reps=f["biological_replicates"]
        if (len(reps)!=1 or reps[0] in seen or f["status"]!="released" or f["assembly"]!=assembly
                or f["file_format"]!="bam" or f["analyses"][0]["@id"]!=peak["analyses"][0]["@id"]
                or f["mapped_run_type"]!=("paired-ended" if t["assay"]=="atac" else "single-ended")):
            raise ValueError("Mismatched or repeated alignment")
        seen.update(reps)
        cloud=f["cloud_metadata"]
        if int(f["file_size"])!=cloud["file_size"]:
            raise ValueError("Cloud size mismatch")
        yield dict(species=t["species"],assay=t["assay"],tissue=t["tissue"],experiment=t["experiment"],
                   peak=t["file"],qc=t["qc"],analysis=peak["analyses"][0]["@id"].split("/")[2],
                   assembly=assembly,rep=reps[0],file=f["accession"],layout=f["mapped_run_type"],
                   size=f["file_size"],md5=f["md5sum"],url=cloud["url"])
    if not hits or seen!=set(peak["biological_replicates"]):
        raise ValueError("Incomplete alignment lineage")


def build(source,out):
    with (HERE/"tracks.tsv").open() as f:
        tracks=list(csv.DictReader(f,delimiter="\t"))
    keys={(r["species"],r["assay"],r["tissue"]) for r in tracks}
    if keys!={(s,a,t) for s in GENOMES for a in ASSAYS for t in TISSUES} or len(keys)!=len(tracks):
        raise ValueError("Incomplete tissue panel")
    rows=[]
    for t in tracks:
        exp=json.loads((source/(t["experiment"]+".json")).read_bytes())
        rows.extend(alignments(t,exp))
    if len(set(r["file"] for r in rows))!=len(rows):
        raise ValueError("Ambiguous alignment")
    rows.sort(key=lambda r:-int(r["size"]))
    with out.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def acquire(r,bam):
    if (not re.fullmatch("ENCFF[A-Z0-9]{6}",r["file"]) or not
            re.fullmatch(r"https://encode-public\.s3\.amazonaws\.com/[\d/]+[a-f0-9-]+/"+r["file"]+r"\.bam",r["url"])):
        raise ValueError("Invalid public reference")
    subprocess.run(["curl","--fail","--show-error","--silent","--retry","5","--connect-timeout","40",
                    "--speed-limit","10000","--speed-time","180","--max-filesize",r["size"],
                    "--output",str(bam),r["url"]],check=True)
    if bam.stat().st_size!=int(r["size"]):
        raise ValueError("Truncated public object")
    check(bam,r["md5"])


def position(start,end,reverse,window,minus):
    """Unshifted aligned 5-prime base, oriented to the stored input sequence."""
    p=(end-1 if reverse else start)-window
    if not 0<=p<300:
        return None
    return (299-p if minus else p,int(bool(reverse)^minus))


def extract(handle,rows,idx):
    data=np.zeros((len(idx),300,2),dtype=np.int32)
    for i,k in enumerate(idx):
        r=rows[k]
        left=int(r["start"])
        if len(r["dna"])!=300 or r["strand"] not in ("+","-") or left<0 or left+300>handle.get_reference_length(r["chrom"]):
            raise ValueError("Wrong promoter coordinates")
        for read in handle.fetch(r["chrom"],left,left+300):
            if read.flag & 0xF04 or read.mapping_quality<30:
                continue
            p=position(read.reference_start,read.reference_end,read.is_reverse,left,r["strand"]=="-")
            if p is not None:
                data[i,p[0],p[1]]+=1
    return data


def run(root,output,index):
    import pysam
    with LOCK.open() as f:
        sources=list(csv.DictReader(f,delimiter="\t"))
    if not 0<=index<len(sources):
        raise ValueError("Unregistered sample")
    r=sources[index]
    out=output/r["file"]
    if out.exists():
        raise FileExistsError(out)
    rows,_=load(root)
    idx=np.array([i for i,t in enumerate(rows) if t["species"]==r["species"]])
    print("Source",r["file"],r["size"],len(idx),flush=True)
    with TemporaryDirectory(prefix="dna_profiles_",dir=output) as temp:
        bam=Path(temp)/"input.bam"
        acquire(r,bam)
        print("Verified alignment",flush=True)
        pysam.index("-@", "1",str(bam))
        with pysam.AlignmentFile(bam,"rb",require_index=True) as f:
            data=extract(f,rows,idx)
            mapped=int(f.mapped)
        if not mapped or not data.sum():
            raise ValueError("Empty profile file")
        out.mkdir()
        target=out/"profiles.npz"
        np.savez_compressed(target,ids=idx,counts=data)
        stats=dict(file=r["file"],mapped=mapped,windows=len(idx),nonzero=int((data.sum((1,2))>0).sum()),
                   ends=int(data.sum()),sha=hashlib.sha256(target.read_bytes()).hexdigest())
        save(out,[stats],cohort=COHORT,external=EXTERNAL,source=r,pysam=pysam.__version__,
             definition="Unshifted aligned 5-prime ends, MAPQ >=30, exclude 0xF04. No control subtraction.")
        print(stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata",type=Path)
    p.add_argument("--root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--index",type=int)
    args=p.parse_args()
    if args.metadata:
        build(args.metadata,args.out)
    else:
        run(args.root,args.out,args.index)
