"""Read existing public motif scores as covariates for paired tissue benchmarks."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from intervention import verified
from tissue_data import TISSUES,ASSAYS
from zsv import save

MOTIFS=("MA0139.2","MA1929.2","MA1930.2")
JASPAR="ae4f77a17256c7b8b7b73402810c1ecf4fc411e9ad7832cdc87d586dee9a4a15"


def matrices(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=JASPAR:
        raise ValueError("Motif snapshot")
    lines=path.read_text().splitlines()
    result=[]
    for name in MOTIFS:
        i=lines.index("MOTIF "+name+" CTCF")
        n=int(lines[i+1].split(" w=")[1].split()[0])
        x=np.array([v.split() for v in lines[i+2:i+2+n]],float)
        if x.shape!=(n,4):
            raise ValueError(name)
        result.append(np.log((x+.001)/.251))
    return result


def features(seq,mats):
    codes=np.array([["ACGT".index(x) for x in s] for s in seq],np.int16)
    rc=3-codes[:,::-1]
    gc=((codes==1)|(codes==2)).mean(1)
    cg=((codes[:,:-1]==1)&(codes[:,1:]==2)).mean(1)
    blocks=[]
    for orient in (codes,rc):
        words=np.lib.stride_tricks.sliding_window_view(orient,4,axis=1)@np.array([64,16,4,1])
        freq=np.stack([np.bincount(v,minlength=256) for v in words])
        maxima=[]
        for mat in mats:
            values=sum(w[orient[:,i:i+orient.shape[1]-len(mat)+1]] for i,w in enumerate(mat))
            maxima.append(values.max(1))
        blocks.append((freq,np.column_stack(maxima)))
    return np.column_stack((gc,cg,np.maximum(blocks[0][1],blocks[1][1]),blocks[0][0]+blocks[1][0]))


def run(source,meme,out):
    base,records=verified(source)
    mats=matrices(meme)
    out.mkdir()
    stats=[]
    for j in range(5):
        rows=[r for r in records if int(r["panel"])==j]
        x=features([r["dna"] for r in rows],mats)
        y=np.array([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in rows])
        path=out/f"{j}.npz"
        np.savez_compressed(path,x=x,y=y)
        stats.append(dict(panel=j,rows=len(x),width=x.shape[1],sha=hashlib.sha256(path.read_bytes()).hexdigest()))
    save(out,stats,cohort=base["scores_sha256"],motif=JASPAR)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","meme","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
