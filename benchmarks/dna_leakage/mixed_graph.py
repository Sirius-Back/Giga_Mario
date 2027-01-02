"""Grouping stress under variable lengths, local overlap and uneven family sizes."""
import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np

from controls import macro_f1
from expression import assignment
from rna_graph import features,mutual,train
from stress import hashfrag
from zsv import metrics,save

CASES = ("short","long","local","complex")


def sample(case,seed,n=200):
    rng,labels,order = map(np.random.default_rng,np.random.SeedSequence([1460,seed,CASES.index(case)]).spawn(3))
    def random(k):
        return rng.integers(0,4,k)
    def text(x):
        return "".join(np.array(list("ACGT"))[x])
    rows = []
    for i in range(n):
        size = 2 if case in ("short","long") else (1,2,3,4)[i%4]
        length = 96 if case=="short" else 288 if case=="long" else rng.integers(160,301)
        parent = random(length)
        for j in range(size):
            x = parent.copy()
            if j:
                rate = .12 if case!="complex" else (.08,.18,.28)[j-1]
                x = (x+(rng.random(length)<rate)*rng.integers(1,4,length))%4
                if case=="local":
                    x[length//2:] = random(length-length//2)
                if case=="complex":
                    x = np.concatenate((x[:48],random(7),x[48:100],x[105:]))
                    x[-36:] = np.tile(x[:6],6)
                    if j%2:
                        x = 3-x[::-1]
            rows.append((text(x),i))
    rows = [rows[i] for i in order.permutation(len(rows))]
    dna,ids = zip(*rows)
    family = np.array(ids)
    if len(set(dna))!=len(dna):
        raise ValueError("Duplicate")
    return list(dna),family,labels.integers(2,size=(n,64))[family],np.flatnonzero(family<n*4//5).tolist()


def methods(seq,ids,dest):
    yield "random",dict(enumerate(range(len(seq)))),0.
    yield "oracle",dict(enumerate(ids)),0.
    for w,t in ((7,25),(5,20)):
        start = time.perf_counter()
        for name,g in hashfrag(dest/f"w{w}",seq,w,[t]):
            yield name,g,time.perf_counter()-start
    start = time.perf_counter()
    x = features(seq)
    yield "k4",mutual(x@x.T),time.perf_counter()-start
    start = time.perf_counter()
    yield "vgae",train(features(seq),1447,dest),time.perf_counter()-start


def pairs(ids,groups):
    def total(q):
        return sum(n*(n-1)//2 for n in Counter(q).values())
    truth,joined,correct = total(ids),total(groups),total(zip(ids,groups))
    return dict(correct=correct,missed=truth-correct,spurious=joined-correct,truth=truth,
                unrelated=len(ids)*(len(ids)-1)//2-truth)


def panel(case,seed,out):
    d = out/f"{case}_{seed}"
    d.mkdir()
    dna,family,y,dev = sample(case,seed)
    x = features(dna)
    sim = x@x.T
    np.savez_compressed(d/"panel.npz",dna=dna,family=family,y=y,dev=dev)
    for name,g,t in methods([dna[i] for i in dev],family[dev],d):
        group = [g[i] for i in range(len(dev))]
        pair = pairs(family[dev],group)
        for s in range(5):
            roles,info = assignment(g,seed*10+s,dev,dna,family)
            row = dict(case=case,panel=seed,stage="development" if seed<14605 else "held",
                       method=name,rep=s,seconds=t,**pair,**info)
            if roles is None:
                yield row
                continue
            tr = np.flatnonzero(roles=="train")
            nn = tr[sim[:,tr].argmax(1)]
            score = metrics(*(macro_f1(y[roles==r],y[nn[roles==r]],2) for r in ("train","val","test","zsv")))
            np.savez_compressed(d/f"{name}_{s}.npz",roles=roles,group=group,nn=nn)
            yield row|score


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    result = []
    for seed in range(14600,14610):
        for case in CASES:
            result.extend(panel(case,seed,args.out))
            print(case,seed,len(result),flush=True)
    save(args.out,result,encoder_seed=1447,development=list(range(14600,14605)),held=list(range(14605,14610)))
