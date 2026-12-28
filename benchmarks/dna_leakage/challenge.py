"""Independent panels with fixed and shifted sequence origins."""
import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np

from audit import allocate
from controls import macro_f1
from stress import draw, graph_groups, hashfrag
from zsv import integrity, metrics, save


def ridge_predict(similarity, train, truth, penalty=.01):
    kernel = np.exp(15.*(similarity.astype(float)/100.-1.))
    gram = kernel[np.ix_(train,train)] + penalty*np.eye(len(train))
    coef = np.linalg.solve(gram, 2.*truth[train]-1.)
    return (kernel[:,train] @ coef > 0).astype(int), coef


def experiment(dest, seed, shift):
    dest.mkdir()
    x, y, family = draw(seed, .4)
    if shift:
        # Change the origin of one randomly chosen member. Preserve family labels.
        rows = np.unique(family,return_index=True)[1]
        x[rows] = np.roll(x[rows], shift, axis=1)
    dev = np.flatnonzero(family < 800)
    text = ["".join("ACGT"[j] for j in v) for v in x]
    feat = np.eye(4,dtype=np.float32)[x].reshape(len(x),-1)
    s = feat @ feat.T
    rev = np.eye(4,dtype=np.float32)[3-x[dev,::-1]].reshape(len(dev),-1)
    identity = np.maximum(s[np.ix_(dev,dev)],feat[dev]@rev.T)
    candidates = [("aligned_50",graph_groups(identity,50)),
                  ("random",dict(enumerate(range(len(dev)))))]
    for word in (7,5):
        candidates.extend(hashfrag(dest/f"w{word}",[text[i] for i in dev],word,(15,20,25)))
    np.savez_compressed(dest/"panel.npz",x=x,y=y,family=family)
    for name,g in candidates:
        info = dict(seed=seed, shift=shift, method=name, groups=len(set(g.values())),
                    largest=max(Counter(g.values()).values()))
        targets = {"test":160,"val":160,"train":1280}
        try:
            a = allocate(g,targets,seed)
            if any(abs(Counter(a.values())[r]-v)>16 for r,v in targets.items()):
                raise ValueError("Unmatched allocation")
        except ValueError:
            for model in ("1nn","kernel"):
                yield dict(**info,model=model,status="infeasible")
            continue
        roles = dict.fromkeys(range(len(x)),"zsv")
        roles.update({int(dev[j]):v for j,v in a.items()})
        check = integrity(dict(enumerate(text)),dict(enumerate(family)),roles)
        idx = {r:np.flatnonzero(np.asarray(list(roles.values()))==r) for r in ("train","val","test","zsv")}
        train = idx["train"]
        nn = y[train[s[:,train].argmax(1)]]
        pred, coef = ridge_predict(s,train,y)
        np.savez_compressed(dest/f"{name}.npz",roles=list(roles.values()),train=train,
                            nn=nn,kernel=pred,coef=coef)
        for model, p in (("1nn",nn),("kernel",pred)):
            scores = metrics(**{r:macro_f1(y[i],p[i],2) for r,i in idx.items()})
            yield dict(**info,model=model,status="ok",**check,**scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    for seed in range(501,506):
        for shift in (0,10):
            rows.extend(experiment(args.out/f"{seed}_{shift}",seed,shift))
            print(seed,shift,len(rows),flush=True)
    save(args.out,rows,hashfrag=version("hashFrag"),rate=.4,penalty=.01)


if __name__ == "__main__":
    main()
