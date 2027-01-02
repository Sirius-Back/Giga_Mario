"""Verify the locked tissue alignment series and construct fixed quantitative targets."""
import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path

import numpy as np

from frozen_tissue import COHORT, EXTERNAL, load
from intervention import verified
from profile_inputs import LOCK
from tissue_data import ASSAYS, TISSUES, GENOMES
from zsv import save, source_revision

DEFINITION="Unshifted aligned 5-prime ends, MAPQ >=30, exclude 0xF04. No control subtraction."
TRACKS=tuple((a,t) for a in ASSAYS for t in TISSUES)
CHANNELS=[a+"_"+t for a,t in TRACKS]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roster(lock=LOCK):
    with lock.open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    with LOCK.with_name("tracks.tsv").open() as f:
        tracks={(r["species"],r["assay"],r["tissue"]):r for r in csv.DictReader(f,delimiter="\t")}
    expected={(s,a,t) for s in GENOMES for a,t in TRACKS}
    reps=defaultdict(set)
    if set(tracks)!=expected or len(rows)!=28 or len(set(r["file"] for r in rows))!=28:
        raise ValueError("Missing or repeated alignment")
    for r in rows:
        key=r["species"],r["assay"],r["tissue"]
        if key not in expected or r["assembly"]!=GENOMES[key[0]][1]:
            raise ValueError("Unknown species, assembly or target")
        p=tracks[key]
        if (r["peak"],r["qc"],r["experiment"])!=(p["file"],p["qc"],p["experiment"]):
            raise ValueError("Peak or QC mismatch")
        if r["rep"] in reps[key]:
            raise ValueError("Repeated biological replicate")
        reps[key].add(r["rep"])
    if set(reps)!=expected:
        raise ValueError("Incomplete panel")
    return rows


def check_record(folder,row,expected):
    meta,records=verified(folder)
    if (meta["cohort"],meta["external"],meta["definition"],meta["source"])!=(COHORT,EXTERNAL,DEFINITION,row):
        raise ValueError("Wrong assay or cohort")
    if len(records)!=1:
        raise ValueError("Ambiguous input")
    info=records[0]
    p=folder/"profiles.npz"
    if info["file"]!=row["file"] or sha(p)!=info["sha"]:
        raise ValueError("Profile checksum mismatch")
    with np.load(p,allow_pickle=False) as f:
        ids,data=f["ids"],f["counts"]
    if ids.dtype.kind not in "iu" or not np.array_equal(ids,expected):
        raise ValueError("Promoter ID or order mismatch")
    if data.shape!=(len(expected),300,2) or data.dtype!=np.int32 or np.any(data<0):
        raise ValueError("Invalid strand-resolved counts")
    totals=data.sum((1,2))
    if (int(info["mapped"])<=0 or int(info["windows"])!=len(expected) or not totals.any()
            or int(info["ends"])!=totals.sum() or int(info["nonzero"])!=np.count_nonzero(totals)):
        raise ValueError("Inconsistent library statistics")
    return info,data


def aggregate(arrays,depth):
    """Use equal library weights after per-million scaling, without pooled depth fitting."""
    x=np.asarray(arrays)
    d=np.asarray(depth,dtype=np.float64)
    if (x.ndim!=4 or x.shape[2:]!=(300,2) or x.dtype.kind not in "iu" or np.any(x<0)
            or not len(x) or d.shape!=(len(x),) or not np.isfinite(d).all() or np.any(d<=0)):
        raise ValueError("Invalid library stack")
    rate=np.mean(x*(1e6/d[:,None,None,None]),axis=0)
    total=rate.sum((1,2))
    # Interleave + and - channels within each of 30 ten-base bins.
    binned=rate.reshape(len(rate),30,10,2).sum(2).reshape(len(rate),60)
    shape=np.divide(binned,total[:,None],out=np.zeros_like(binned),where=total[:,None]>0)
    np.testing.assert_allclose(shape.sum(1),(total>0).astype(float),atol=1e-12,rtol=0.)
    return np.log1p(total),shape,x.astype(np.int64).sum((0,2,3))


def run(root,profiles,out,partial=False):
    source_revision()
    locked=roster()
    rows,_=load(root)
    idx={s:np.array([j for j,r in enumerate(rows) if r["species"]==s]) for s in GENOMES}
    if {s:len(ids) for s,ids in idx.items()}!={"human":4526,"mouse":4550}:
        raise ValueError("Wrong window cohort")
    present={p.name for p in profiles.glob("ENCFF*") if (p/"manifest.json").is_file()}
    required={r["file"] for r in locked}
    if not present or present-required or (not partial and present!=required):
        raise ValueError("Unexpected or incomplete series")
    groups=defaultdict(list)
    for row in locked:
        if row["file"] in present:
            groups[row["species"],row["assay"],row["tissue"]].append(row)
    report=[]
    n=len(rows)
    if not partial:
        level=np.full((n,len(TRACKS)),np.nan)
        shape=np.full((n,len(TRACKS),60),np.nan)
        ends=np.full((n,len(TRACKS)),-1,dtype=np.int64)
    for (sp,a,t),sources in sorted(groups.items()):
        arrays=[]
        depths=[]
        for r in sorted(sources,key=lambda r:int(r["rep"])):
            info,counts=check_record(profiles/r["file"],r,idx[sp])
            report.append(dict(**info,species=sp,assay=a,tissue=t,rep=r["rep"],qc=r["qc"],
                               forward=int(counts[:,:,0].sum()),reverse=int(counts[:,:,1].sum())))
            arrays.append(counts)
            depths.append(int(info["mapped"]))
        if not partial:
            k=TRACKS.index((a,t))
            level[idx[sp],k],shape[idx[sp],k],ends[idx[sp],k]=aggregate(arrays,depths)
    if not partial:
        if not np.isfinite(level).all() or not np.isfinite(shape).all() or (ends<0).any():
            raise ValueError("Incomplete quantitative targets")
        np.testing.assert_array_equal(level>0,ends>0)
    out.mkdir(exist_ok=False)
    target=None
    if not partial:
        p=out/"targets.npz"
        np.savez_compressed(p,ids=np.arange(n),log_rate=level,shape=shape,ends=ends)
        target=sha(p)
    save(out,report,cohort=COHORT,external=EXTERNAL,partial=partial,missing=sorted(required-present),
         source=sha(LOCK),definition=DEFINITION,channels=CHANNELS,target_sha256=target,
         unit="log1p(mean replicate ends per million index-mapped alignments)",
         profile="30 ten-base bins with two interleaved orientations. Zero ends means unavailable shape.")
    print("Verified",len(report),"of",len(locked),"files, targets",target,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","profiles","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--partial",action="store_true",help="Verify completed files only. Never write targets.")
    run(**vars(p.parse_args()))
