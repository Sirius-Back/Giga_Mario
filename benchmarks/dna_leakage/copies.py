"""Named positive control with exact copies and fixed queries, never a candidate split."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from controls import macro_f1
from zsv import integrity,metrics,save


def experiment(seed):
    dna,mask,order=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(3))
    x=dna.integers(0,4,(1024,64))
    y=mask.integers(0,2,(1024,64))
    bases=["".join("ACGT"[q] for q in v) for v in x]
    ids=np.arange(len(x))
    roles=dict(enumerate(["train"]*512+["val"]*128+["test"]*128+["zsv"]*256))
    queries=np.column_stack([order.permutation(np.arange(a,a+128)) for a in (512,640)])
    for count in (0,32,64,96,128):
        current=ids.copy()
        current[:2*count]=queries[:count].ravel()
        info=integrity({i:bases[k] for i,k in enumerate(current)},dict(enumerate(current)),roles)
        for k in ("val_kin","val_exact_rc","test_kin","test_exact_rc"):
            if info[k]!=count:
                raise ValueError(f"{k} expected {count}")
        feat=np.eye(4,dtype=np.float32)[x[current]].reshape(len(x),-1)
        nearest=current[(feat@feat[:512].T).argmax(1)]
        for task,target in (("mask",y),("base",(x==0).astype(int))):
            estimates=target[nearest] if task=="mask" else target[current]
            scores={}
            for r in ("train","val","test","zsv"):
                q=[i for i in roles if roles[i]==r]
                scores[r]=macro_f1(target[current[q]],estimates[q],2)
            yield dict(control="intentional_copies",seed=seed,exposure=count/128,task=task,
                       model="1nn" if task=="mask" else "known_rule",**info,**metrics(**scores))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    out=p.parse_args().out
    out.mkdir(parents=True,exist_ok=False)
    save(out,[r for seed in range(801,811) for r in experiment(seed)],control=True)
