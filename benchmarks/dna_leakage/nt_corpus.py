"""Audit the released NT-v2 multispecies lists separately from potential reference matches."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import re

from frozen_tissue import COHORT, EXTERNAL, NT, RC
from intervention import verified
from nt_transfer import table
from profile_panel import sha
from quantitative_grid import GROUPS, locked, plan
from tissue_data import GENOMES, check
from zsv import save

REVISIONS={"release":"2f4b74ca1e83e18c8c6e18f208c709b746c98b1d",
           "updated":"b7326579fa3528b5896f5f4aa1554ad69ad5f105"}
MODEL="81b29e5786726d891dbf929404ef20adca5b36f1"
ASSEMBLIES={"hg38":"GCF_000001405.40_GRCh38.p14","mm10":"GCF_000001635.26_GRCm38.p6",
            "mm39":"GCF_000001635.27_GRCm39"}
TARGETS={"human":"hg38","mouse":"mm39"}
REFERENCES={"hg38":GENOMES["human"][2],"mm10":GENOMES["mouse"][2],
            "mm39":"db2e9ace19fb84697ff1c5a4c709599d"}
CHAIN="mm10ToMm39.over.chain.gz"
BUILDER="multi_species_genomes.py"
CODE="26d3796bae1c5560f762689cd1ac834703da6116614de18bdb2c0967fb8cacc4"
INPUTS={
    "urls.txt":"3320f9695b1ada9c6852caa152f36a608effda9436c65d5a7aabea8a693831e4",
    "original_urls.csv":"9798d293740b9b7e801fc13f4ff78c490600c60c1992fe61099ceada67d5de64",
    "release_urls.txt":"ff2ee0820c48ea554231378396ecdcd3037e7509580a0c12eadc655953eac2af",
    BUILDER:CODE,"release_"+BUILDER:CODE,
    "hg38.alias":"17b722eba14273aa36b9b490762f9ef079af298f0fadf9669623fbf96493c802",
    "mm10.alias":"72a577fbe489144037c396eae1a56816349bb9a511fc6002c48da1ee6a854645",
    "mm39.alias":"4824ffcdfb92ac68eb0ba2abd1af8aba737f24a76f4a9f8a97d9b51fac825770",
    CHAIN:"5e7589d8374e299706b5ef0ef06dbbc5818f3bd0aef72003f2d3b767225af9a1",
    ASSEMBLIES["hg38"]+"_assembly_report.txt":"04e40091e427dae4f0c7dcc1b67792b8d4d5413903ea6b1d171840664e2da989",
    ASSEMBLIES["mm10"]+"_assembly_report.txt":"56b946a55667fa288bf5cfbd3b28caf3051cace038d25609ba6b9e74f1ac8074",
    ASSEMBLIES["mm39"]+"_assembly_report.txt":"e3fb259bf1d1ee3b646c1f697a39c8394a6342d790fca9c1b36a8c873063ae26",
}
WIDTH=300
STRIDES=(6000,12000)


def split(n,position):
    """Use one-based file positions and the two literal 50-entry tail slices."""
    if not 1<=position<=n or n<=100:
        raise ValueError("Invalid manifest row")
    return "train" if position<=n-100 else "validation" if position<=n-50 else "test"


def accessions(path):
    ids=[]
    for line in path.read_text().splitlines():
        matches=set(re.findall(r"GCF_\d+\.\d+",line))
        if len(matches)!=1:
            raise ValueError("Expected a single versioned accession per URL")
        ids.append(matches.pop())
    if len(set(ids))!=len(ids):
        raise ValueError("Repeated assembly")
    return ids


def inventories(folder):
    for name,digest in INPUTS.items():
        check(folder/name,digest,"sha256")
    original=accessions(folder/"original_urls.csv")
    result=[]
    for name,file in (("release","release_urls.txt"),("updated","urls.txt")):
        ids=accessions(folder/file)
        for sp,build in TARGETS.items():
            accession=ASSEMBLIES[build].rsplit("_",1)[0]
            position=ids.index(accession)+1
            result.append(dict(snapshot=name,revision=REVISIONS[name],species=sp,assembly=accession,
                               original_position=original.index(accession)+1,position=position,
                               total=len(ids),train=len(ids)-100,validation=50,test=50,
                               published_split=split(len(ids),position),checkpoint_use="unknown"))
    return result


def reference(folder,path,build):
    from Bio import SeqIO
    check(path,REFERENCES[build])
    genome=SeqIO.to_dict(SeqIO.parse(str(path),"twobit"))
    with (folder/(build+".alias")).open() as f:
        aliases={r[0]:r[1:] for r in csv.reader(f,delimiter="\t") if r and not r[0].startswith("#")}
    primary={}
    with (folder/(ASSEMBLIES[build]+"_assembly_report.txt")).open() as f:
        for r in csv.reader(f,delimiter="\t"):
            if not r or r[0].startswith("#") or r[1]!="assembled-molecule" or r[2] in ("MT","Y"):
                continue
            chrom=r[9]
            if (r[5]!="=" or r[6] not in aliases[chrom] or r[4] not in aliases[chrom]
                    or len(genome[chrom])!=int(r[8]) or chrom in primary):
                raise ValueError("Mismatched chromosome identity")
            primary[chrom]=r[6]
    if len(primary)!=(23 if build=="hg38" else 20):
        raise ValueError("Missing canonical chromosome")
    return genome,primary


def chains(path,old,new):
    from Bio import Align
    result=defaultdict(list)
    with gzip.open(path,"rt") as f:
        for a in Align.parse(f,"chain"):
            if a.target.id not in old[1]:
                continue
            if len(old[0][a.target.id])!=len(a.target) or len(new[0][a.query.id])!=len(a.query):
                raise ValueError("Chain assembly differs")
            for (s,u),(e,v) in zip(a.coordinates.T,a.coordinates.T[1:]):
                if e>s and u!=v:
                    if e-s!=abs(v-u):
                        raise ValueError("Inconsistent block")
                    result[a.target.id].append((int(s),int(e),a.query.id,int(u),int(v)))
    return result


def placements(blocks,start):
    """Only gap-free, single-block placements of the complete query are eligible."""
    hits=set()
    for s,e,chrom,u,v in blocks:
        if s<=start and start+WIDTH<=e:
            offset=start-s
            hits.add((chrom,u+offset,False) if u<v else (chrom,u-offset-WIDTH,True))
    return hits


def contained(start,length,stride):
    """Geometry of the public generator before random token offsets or masking."""
    if start<0 or start+WIDTH>length or stride not in STRIDES:
        raise ValueError("Invalid chromosome coordinate or generator setting")
    chunk=start//stride
    return chunk<(length-200)//stride and start+WIDTH<=(chunk+1)*stride+200


def window(genome,chrom,start,reverse):
    seq=str(genome[chrom].seq[start:start+WIDTH]).upper()
    return seq.translate(RC)[::-1] if reverse else seq


def audit(row,refs,mapping):
    sp,c,x=row["species"],row["chrom"],int(row["start"])
    origin,primary=refs["hg38" if sp=="human" else "mm10"]
    if c not in primary or row["strand"] not in ("+","-") or len(row["dna"])!=WIDTH:
        raise ValueError("Unexpected query")
    original=window(origin,c,x,False)
    if window(origin,c,x,row["strand"]=="-")!=row["dna"]:
        raise ValueError("Query disagrees with the original assembly")
    hits={(c,x,False)} if sp=="human" else placements(mapping[c],x)
    report=dict(species=sp,status="ambiguous" if hits else "unmapped",reverse=0,
                exact_6000=0,exact_12000=0)
    if len(hits)!=1:
        return report
    d,y,reverse=hits.pop()
    target,canonical=refs[TARGETS[sp]]
    report["reverse"]=int(reverse)
    if d not in canonical:
        report["status"]="nonprimary"
    elif window(target,d,y,reverse)!=original:
        report["status"]="different"
    else:
        report["status"]="exact"
        for stride in STRIDES:
            report["exact_"+str(stride)]=int(contained(y,len(target[d]),stride))
    return report


def run(root,mapping,reference_dir,encoder,metadata,hg38,mm10,mm39,out):
    if out.exists():
        raise FileExistsError(out)
    inventory=inventories(metadata)
    top,_=verified(encoder)
    if (top["cohort"]!=COHORT or top["external"]!=EXTERNAL or top["random"] or
            top["model"]["commit"]!=MODEL or top["model"]["sha256"]!=NT["model.safetensors"]):
        raise ValueError("Wrong pretrained checkpoint receipt")
    cohort=locked(root,mapping,reference_dir)
    refs={build:reference(metadata,path,build) for build,path in zip(("hg38","mm10","mm39"),(hg38,mm10,mm39))}
    tiles=chains(metadata/CHAIN,refs["mm10"],refs["mm39"])
    queries={}
    for tag,q in plan(cohort,0):
        for role,indices in q.items():
            source=tag["source"]
            sp=source if role in ("train","source_val") else ("mouse" if source=="human" else "human")
            key=sp,role,tag["method"] if role=="train" else "shared"
            ids=tuple(map(int,indices))
            if queries.setdefault(key,ids)!=ids or len(set(ids))!=len(ids):
                raise ValueError("Unpaired query roles")
    if len(queries)!=18:
        raise ValueError("Wrong role count")
    lookup={i:audit(cohort[0][i],refs,tiles) for i in sorted(set().union(*queries.values()))}
    summaries=[]
    for (sp,role,arm),ids in sorted(queries.items()):
        members=[lookup[i] for i in ids]
        if {m["species"] for m in members}!={sp}:
            raise ValueError("Mixed species")
        counts=Counter(r["status"] for r in members)
        statuses=("unmapped","ambiguous","nonprimary","different","exact")
        if sum(counts[k] for k in statuses)!=len(ids):
            raise ValueError("Incomplete mapping")
        summaries.append(dict(species=sp,role=role,arm=arm,n=len(ids),**{k:counts[k] for k in statuses},
                              **{k:sum(r[k] for r in members) for k in ("reverse","exact_6000","exact_12000")}))
    out.mkdir()
    table(out/"inventory.tsv",inventory)
    table(out/"mappings.tsv",[dict(index=i,**v) for i,v in lookup.items()])
    save(out,summaries,inventory=sha(out/"inventory.tsv"),mappings=sha(out/"mappings.tsv"),
         inputs=INPUTS,assemblies=ASSEMBLIES,references=REFERENCES,graph=GROUPS,assignment_source=cohort[-1],
         model=top["model"],encoder=top["scores_sha256"],n_unique=len(lookup),
         note="Reference matches and potential chunks only. Checkpoint membership unknown for both species.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference-dir","encoder","metadata","hg38","mm10","mm39","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
