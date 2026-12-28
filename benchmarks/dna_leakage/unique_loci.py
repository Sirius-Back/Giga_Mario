"""Remove MPRA technical orientations with identical targets before panel allocation."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from intervention import verified
from zsv import save

RC=str.maketrans("ACGT","TGCA")


def genomic(r):
    s=r["dna"]
    if r["strand"] not in ("+","-") or len(s)!=200:
        raise ValueError("Placement")
    return s if r["strand"]=="+" else s.translate(RC)[::-1]


def select(rows,tracks):
    used={}
    seqs=set()
    for i,r in enumerate(rows):
        loc=(r["chrom"],int(r["start"]))
        seq=genomic(r)
        if loc not in used:
            key=min(seq,seq.translate(RC)[::-1])
            if key in seqs:
                raise ValueError("Different loci with identical insert")
            seqs.add(key)
            used[loc]=i
            continue
        j=used[loc]
        first=rows[j]
        if genomic(first)!=seq or float(first["mpra"])!=float(r["mpra"]):
            raise ValueError("Conflicting coordinate or label")
        for track in tracks.values():
            orient=1 if first["strand"]==r["strand"] else -1
            np.testing.assert_array_equal(track[j],track[i,::orient])
    return list(used.values())


def run(root,out):
    base,records=verified(root/"assays")
    fm,_=verified(root/"folds")
    cap,_=verified(root/"uncapped_full")
    if cap["crossing"] or fm["source"]!=base["scores_sha256"] or cap["source"]!=fm["source"]:
        raise ValueError("Survey linkage")
    path=root/"assays/profiles.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=base["profiles"]:
        raise ValueError("Profiles")
    with np.load(path) as f:
        np.testing.assert_array_equal(f["ids"],[r["id"] for r in records])
        tracks={k:f[k] for k in f.files if k!="ids"}
        keep=select(records,tracks)
        out.mkdir(parents=True)
        np.savez_compressed(out/"profiles.npz",**{k:f[k][keep] for k in f.files})
    # Retain the stricter quarantine obtained before dropping redundant records.
    with np.load(root/"folds/graph.npz") as f:
        for name in ("strict","high","group"):
            ids=f[name]
            if set(ids)!=set(ids[keep]):
                raise ValueError("Inconsistent orientation groups")
        np.savez_compressed(out/"survey.npz",index=keep,**{k:f[k][keep] for k in f.files})
    sha=lambda k:hashlib.sha256((out/k).read_bytes()).hexdigest()
    save(out,[records[i] for i in keep],source=base["scores_sha256"],profiles=sha("profiles.npz"),
         survey=sha("survey.npz"),cap=cap["scores_sha256"],n=len(keep),removed=len(records)-len(keep))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
