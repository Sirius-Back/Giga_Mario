"""Promoter sensitivity on retained genes. Use no coding sequence features."""
import time

import numpy as np

from coding import kernel
from compara import locus
from expression import main
from rna_graph import graphs
from stress import hashfrag


def promoter_gram(dna):
    if any(len(s)!=300 or set(s)-set("ACGT") for s in dna):
        raise ValueError("Invalid promoter")
    tri = kernel(dna)
    features = []
    for s in dna:
        pieces = [s]+[s[i:i+100] for i in range(0,300,100)]
        features.append([v for p in pieces for v in
                         ((p.count("C")+p.count("G"))/len(p)/.15,p.count("CG")/len(p)/.04)])
    x = np.asarray(features)
    dist = np.square(x[:,None]-x[None,:]).sum(2)
    return tri,(tri+np.exp(-dist/8))/2


def group(seq,aa,rows,dest,inputs):
    yield "random",0,dict(enumerate(range(len(seq)))),0.
    for word,thresholds in ((7,(25,45)),(5,(15,20))):
        begin = time.perf_counter()
        for name,g in hashfrag(dest/f"w{word}",seq,word,thresholds):
            yield name,0,g,time.perf_counter()-begin
    yield "oracle",0,{j:r["family"] for j,r in enumerate(rows)},0.
    yield "chromosome",0,{j:locus(r)[0] for j,r in enumerate(rows)},0.
    yield from graphs(seq,aa,rows,dest,inputs)


if __name__=="__main__":
    main(group)
