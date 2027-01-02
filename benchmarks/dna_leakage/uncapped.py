"""Check whether hit reporting limits changed the K562 external graph."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np
from intervention import verified
from zsv import save


def hits(path):
    counts=Counter()
    high=defaultdict(set)
    with path.open() as f:
        for line in f:
            a,b,v=line.split()
            i,j=int(a[1:]),int(b.split("_")[0][1:])
            counts[i]+=1
            if float(v)>=45:
                high[i].add(j)
    return counts,high


def run(root,out):
    from hashFrag.modules import process_blast_results_module
    meta,records=verified(root/"assays")
    d=root/"folds/survey"
    counts,old=hits(d/"hits.tsv")
    saturated=sorted(i for i,v in counts.items() if v>=500)
    with np.load(root/"folds/graph.npz") as f:
        group=f["group"]
    out.mkdir()
    with (out/"capped.fa").open("w") as f:
        for i in saturated:
            print(">s"+str(i),records[i]["dna"],sep="\n",file=f)
    raw=str(out/"full.tsv")
    subprocess.run(["blastn","-query",str(out/"capped.fa"),"-db",str(d/"hashFrag.blastdb"),
        "-out",raw,"-word_size","7","-gapopen","2","-gapextend","1","-penalty","-1","-reward","1",
        "-max_target_seqs",str(2*len(records)),"-xdrop_ungap","20","-xdrop_gap","30",
        "-xdrop_gap_final","100","-evalue","10","-dust","no","-num_threads","2",
        "-max_hsps","1","-outfmt","6 std score positive gaps","-strand","plus"],check=True)
    path=out/"hits.tsv"
    process_blast_results_module.run(SimpleNamespace(blastn_path=raw,processed_blastn_path=str(path),
        reward=1,penalty=-1,gapopen=2,gapextend=1))
    n,new=hits(path)
    if sorted(n)!=saturated:
        raise ValueError("Query mismatch")
    rows=[dict(query=i,reported=n[i],added=len(new[i]-old[i]),lost=len(old[i]-new[i]),
               crossing=sum(bool(group[j]!=group[i]) for j in new[i])) for i in saturated]
    save(out,rows,source=meta["scores_sha256"],tested=len(rows),limit=len(records)*2,
         **{k:sum(r[k] for r in rows) for k in ("added","lost","crossing")})
    if any(r["crossing"] for r in rows):
        raise ValueError("Rebuild external groups before reporting")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
