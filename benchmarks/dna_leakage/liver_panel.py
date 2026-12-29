"""Verify liver metadata, individual calls and whole-component exclusions."""
from collections import defaultdict,Counter
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from frozen_tissue import COHORT,EXTERNAL,load
from tissue_data import overlap,check
from liver_screen import soft,one
from compara import keys
from zsv import save

MAPPING="0e347e07ea1e4a69c0e55facf103328628f840c15f8c70aad71a190db70cbcd6"
META="4e85bf1cbe077e12e475a869182c78e76e1482c2f7d8edb33dd0385d65eaa097"
ROLES=("source_val","val","test","zsv")
ARMS=("family","hf_w7_t25","hf_w7_t60")


def retained(rows,mapped):
    if len(rows)!=len(mapped):
        raise ValueError("Incomplete mapping")
    drop=set()
    for i,(r,m) in enumerate(zip(rows,mapped)):
        if int(m["index"])!=i or any(r[k]!=m[k] for k in ("block","species","chrom","start")):
            raise ValueError("Incorrect mapped identity")
        if m["status"]!="identical" or m["chrom"]=="chrX":
            drop.add(m["block"])
    return {i for i,r in enumerate(rows) if r["block"] not in drop}


def screened(rows,groups,mapped):
    ids=retained(rows,mapped)
    last={}
    word={}
    family={}
    for i in sorted(ids,key=lambda i:int(mapped[i]["position"])):
        r,m=rows[i],mapped[i]
        key=m["build"],m["chrom"]
        x=int(m["position"])
        if x<last.get(key,-300)+300:
            raise ValueError("Cross-build overlap")
        last[key]=x
        for field in ("mgi","family"):
            if r[field] and family.setdefault((field,r[field]),r["block"])!=r["block"]:
                raise ValueError("Family split")
        for w in keys(r["dna"]):
            if word.setdefault(w,r["block"])!=r["block"]:
                raise ValueError("Exact cross-block 41-mer")
    selected={}
    for sp,g in groups.items():
        alloc={k:np.array([i for i in g[k] if i in ids],int) for k in (*ROLES,"pool",*ARMS)}
        for k,idx in alloc.items():
            src=k not in ("val","test","zsv")
            if len({rows[i]["block"] for i in idx})!=len(idx) or any(
                    (rows[i]["species"]==sp)!=src for i in idx):
                raise ValueError("Role identity")
        selected[sp]=alloc
    return ids,selected


def calls(path,selected,columns):
    idx=defaultdict(list)
    with gzip.open(path,"rt") as f:
        for line in f:
            fields=line.rstrip().split("\t")
            if len(fields)!=columns:
                raise ValueError("Invalid reported peak format")
            c=fields[0]
            x,y=map(int,fields[1:3])
            if not 0<=x<y:
                raise ValueError("Invalid interval")
            idx[c].append((x,y))
    n=sum(map(len,idx.values()))
    if n==0:
        raise ValueError("Empty file")
    index={}
    for c,intervals in idx.items():
        starts,ends=[],[]
        for x,y in sorted(intervals):
            starts.append(x)
            ends.append(max(y,ends[-1] if ends else 0))
        index[c]=starts,ends
    if not {c for c,x in selected}<=set(index):
        raise ValueError("Missing chromosome in peak data")
    return n,np.array([overlap(index,c,x,x+300) for c,x in selected],dtype=np.uint8)


def agreement(x,y):
    a=x.astype(bool)
    b=y.astype(bool)
    union=(a|b).sum()
    expected=a.mean()*b.mean()+(1-a.mean())*(1-b.mean())
    if not union or expected>=1:
        raise ValueError("Uninformative agreement")
    return float((a&b).sum()/union),float(((a==b).mean()-expected)/(1-expected))


def run(root,meta,files,out):
    rows,g=load(root)
    check(meta/"liver.tsv",META,"sha256")
    check(meta/"verified/intervals.tsv",MAPPING,"sha256")
    with (meta/"verified/intervals.tsv").open() as f:
        mapped=list(csv.DictReader(f,delimiter="\t"))
    ids,groups=screened(rows,g,mapped)
    print("retained",len(ids),flush=True)
    with (meta/"liver.tsv").open() as f:
        info=[r for r in csv.DictReader(f,delimiter="\t") if r["candidate"]=="1"]
    pins=json.loads(Path(__file__).with_name("liver_peaks.json").read_text())
    if len(info)!=17 or len(pins)!=17 or set(pins)!={r["gsm"] for r in info}:
        raise ValueError("Sample selection")
    result=[]
    arrays={}
    for sp in ("human","mouse"):
        indexes=sorted(i for i in ids if rows[i]["species"]==sp)
        selected=[(mapped[i]["chrom"],int(mapped[i]["position"])) for i in indexes]
        units=defaultdict(list)
        for r in sorted(info,key=lambda s:s["gsm"]):
            human=sp=="human"
            if human!=(r["series"]=="GSE164870"):
                continue
            gsm=r["gsm"]
            path=files/(gsm+".bed.gz")
            check(path,pins[gsm],"sha256")
            source=meta/"geo"/(gsm+".txt")
            check(source,r["metadata_sha256"],"sha256")
            if not human:
                d=one(soft(source)["Sample_description"])
                j=len(units[r["unit"]])+1
                if d!=f'{r["unit"]} Young technical rep{j}, biological rep{r["unit"][1:]}':
                    raise ValueError("Unverified replicate assignment")
            n,y=calls(path,selected,10 if human else 4)
            if not 0<y.sum()<len(y):
                raise ValueError("No class variation")
            units[r["unit"]].append((gsm,r["sex"],n,y))
        if (len(units)!=(13 if human else 2) or
            any(len(v)!=(1 if human else 2) for v in units.values())):
            raise ValueError("Wrong biological denominator")
        labels=np.full((len(rows),len(units),1 if human else 2),255,dtype=np.uint8)
        male=[]
        for j,unit in enumerate(units.values()):
            male.append(unit[0][1]=="male")
            jac,kap=("","") if human else agreement(unit[0][3],unit[1][3])
            for t,(gsm,sex,n,y) in enumerate(unit):
                labels[indexes,j,t]=y
                result.append(dict(species=sp,unit=j,technical=t,gsm=gsm,sex=sex,peaks=n,windows=len(y),
                                   positives=int(y.sum()),rate=y.mean(),jaccard=jac,kappa=kap))
        if sum(male)!=(7 if human else 2):
            raise ValueError("Male sensitivity mismatch")
        arrays[sp+"_labels"]=labels
        arrays[sp+"_male"]=np.array(male,dtype=bool)
        print(sp,len(indexes),len(male),flush=True)
    out.mkdir()
    for sp,q in groups.items():
        for k,idx in q.items():
            arrays[sp+"_"+k]=idx
    f=out/"inputs.npz"
    np.savez_compressed(f,**arrays)
    save(out,result,cohort=COHORT,external=EXTERNAL,peaks=pins,metadata=META,mapping=MAPPING,
         arrays=hashlib.sha256(f.read_bytes()).hexdigest(),retained=len(ids),
         available={sp:{k:len(idx) for k,idx in a.items()} for sp,a in groups.items()},
         scope="Autosomes in both species. Previously used gene roles with external measurements. Sentinel 255 denotes unavailable labels.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","meta","files","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
