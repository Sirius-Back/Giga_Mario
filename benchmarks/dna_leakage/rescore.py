"""Distinguish inherited and rescanned targets on source-isolated chr22 records."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from audit import read_panel,read_assignments
from coordinates import SOURCE,load
from local_sites import rescan,models
from windows import LEVELS
from zsv import integrity,save


class Trace:
    def __init__(self,rng):
        self.rng,self.flags = rng,set()

    def __getattr__(self,key):
        return getattr(self.rng,key)

    def integers(self,low,high,*args,**kwargs):
        if (low,high)==(0,128):
            self.flags.add("short")
        if (low,high)==(8,21):
            self.flags.add("long")
        return self.rng.integers(low,high,*args,**kwargs)


def run(old,root,windows,out):
    from rare import describe
    out.mkdir(parents=True,exist_ok=False)
    if hashlib.sha256((old/"build_panel.py").read_bytes()).hexdigest()!=SOURCE:
        raise ValueError("Unexpected archive")
    if hashlib.sha256((root/"build_panel.py").read_bytes()).hexdigest()!="260670caa766b123f8711c67994176b559449d0da48135abb6c3b64ea5e0e141":
        raise ValueError("Incorrect replay")
    archive,corrected = load(old/"build_panel.py"),load(root/"build_panel.py")
    rng = np.random.default_rng(archive.SEED)
    motifs = archive.load_motifs(root/"raw/jaspar_vertebrates_meme.txt")
    rows,results = [],[]
    for level in LEVELS:
        rec,pairs = read_panel(root/"panels"/f"human_chr22_damage_{level}.jsonl")
        x = np.array([["ACGT".index(c) for c in r["sequence"]] for r in rec.values()],dtype=np.int64)
        y = np.array([r["sites"] for r in rec.values()],dtype=np.int64)
        fresh = rescan(x,motifs).astype(np.int64)
        np.savez_compressed(out/f"{level}.npz",ids=list(rec),inherited=y,rescanned=fresh)
        labels,groups = read_assignments(windows/f"human_chr22_{level}_component/split.csv")
        integrity({i:r["sequence"] for i,r in rec.items()},groups,labels)
        index = {i:j for j,i in enumerate(rec)}
        for src,child in pairs:
            s = rec[src]["sequence"]
            orig = y[index[src]].astype(np.int8)
            np.testing.assert_array_equal(fresh[index[src]],orig)
            replay = Trace(np.random.default_rng(0))
            replay.rng.bit_generator.state = rng.bit_generator.state
            archive.mutate(s,orig.copy(),float(level),rng)
            derived,mask = corrected.mutate(s,orig.copy(),float(level),replay)
            if derived!=rec[child]["sequence"]:
                raise ValueError("Edit trace drift")
            a,b = y[index[child]],fresh[index[child]]
            np.testing.assert_array_equal(mask,a)
            rows.append(dict(level=level,child=child,role=labels[child],
                             indel="+".join(sorted(replay.flags)) or "none",
                             disagreement=int(np.any(a!=b)),gain=int((a<b).sum()),loss=int((a>b).sum())))
        if level=="0.10":
            idx = {r:np.flatnonzero([labels[i]==r for i in rec]) for r in ("train","val","test","zsv")}
            for name,p in models(x,fresh,idx["train"],out):
                scores = {r:describe(fresh[q],p[q]) for r,q in idx.items()}
                for role,d in scores.items():
                    results.append(dict(model=name,role=role,**d,gap=d["macro_f1"]-scores["zsv"]["macro_f1"]))
        print(level,len(rows),flush=True)
    with (out/"cnn.tsv").open("x") as f:
        writer=csv.DictWriter(f,fieldnames=results[0],delimiter="\t")
        writer.writeheader()
        writer.writerows(results)
    save(out,rows,cnn_sha256=hashlib.sha256((out/"cnn.tsv").read_bytes()).hexdigest(),
         seed=1419,target="rescanned",threshold=.5,arm="component")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("old","root","windows","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
