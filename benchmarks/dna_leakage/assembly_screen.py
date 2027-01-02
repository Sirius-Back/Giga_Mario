"""Localize NCBI Foreign Contamination Screen flags before any autosomal selection."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from refit_ledger import require

HEADER="#seq_id start_pos end_pos seq_len action contam_type coverage contam_details".split()


def inspect(assembly,screen,accession,axes=None):
    info={}
    declared=None
    with assembly.open() as f:
        for line in f:
            if line.startswith("#"):
                if line.startswith("# GenBank assembly accession:"):
                    require(line.split()[-1]==accession,"Unexpected GenBank accession")
                    declared=accession
                continue
            fields=line.rstrip("\n").split("\t")
            role,chrom,kind,gb=fields[1:5]
            length=int(fields[8])
            if gb=="na":
                require((chrom,kind,fields[7])==("MT","Mitochondrion","non-nuclear"),
                        "Missing nuclear GenBank sequence")
                continue
            require(gb not in info and length>0,
                    "Invalid GenBank sequence")
            info[gb]=(role,chrom,kind,length)
    require(declared==accession and info,"Missing GenBank metadata")
    seen=set()
    counts=Counter()
    with screen.open() as f:
        header=next(f)
        require(header.startswith("##") and json.loads(header[2:])[0]==["FCS genome report",2,1]
                and next(f).split()==HEADER,"Invalid FCS header")
        for line in f:
            gb,start,end,size,action,_,_,_=line.rstrip("\n").split("\t")
            require(gb in info,"Unknown FCS sequence")
            role,chrom,kind,length=info[gb]
            require(1<=int(start)<=int(end)<=length==int(size),"Invalid FCS interval")
            require(action in ("REVIEW","EXCLUDE","FIX"),"Unreviewed action")
            require(role in ("unplaced-scaffold","unlocalized-scaffold","assembled-molecule"),
                    "Unknown sequence role")
            if role=="assembled-molecule":
                require(kind=="Chromosome" and chrom in ("X","Y"),"Potential autosomal flag")
                counts[chrom]+=1
            if axes is not None:
                key=chrom if role=="assembled-molecule" else gb
                require(key in axes and axes[key]["autosome"]=="0"
                        and int(axes[key]["bases"])==length,"Unverified nonautosomal axis")
                counts["in_maf"]+=int(axes[key]["in_maf"])
            counts[role]+=1
            counts[action]+=1
            counts["intervals"]+=1
            seen.add(gb)
    return dict(assembly=accession,sequences=len(seen),intervals=counts["intervals"],
                exclude=counts["EXCLUDE"],review=counts["REVIEW"],fix=counts["FIX"],
                unplaced=counts["unplaced-scaffold"],unlocalized=counts["unlocalized-scaffold"],
                sex_chromosome=counts["X"]+counts["Y"],in_maf=counts["in_maf"] if axes is not None else "NA")


def run(folder,axes_path,out):
    with axes_path.open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    result=[]
    for accession in ("GCA_000181335.4","GCA_014441545.1","GCA_000003025.6","GCA_002742125.1"):
        axes={r["chrom"]:r for r in rows if r["assembly"]==accession}
        if accession in ("GCA_000181335.4","GCA_014441545.1"):
            require(axes,"Missing dog or cat axes")
        files=[folder/(accession+"_"+k+"_report.txt") for k in ("assembly","fcs")]
        record=inspect(*files,accession,axes or None)
        for k,path in zip(("assembly","fcs","axes"),[*files,axes_path]):
            record[k+"_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        result.append(record)
    with out.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","axes","out"):p.add_argument(name,type=Path)
    opt=p.parse_args()
    run(opt.folder,opt.axes,opt.out)
