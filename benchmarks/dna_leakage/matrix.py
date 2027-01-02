"""Apply four synthetic tasks to frozen stress folds without using labels to split."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from controls import design, lookup, macro_f1
from zsv import integrity, metrics, save

METHODS = ("random","hf_w7_t25","pangenome_21","aligned_50","oracle")


def targets(x, y, family, seed):
    gc = (design(x)[:,1] - x.shape[1]/2) / np.sqrt(x.shape[1]/4)
    rng = np.random.default_rng([seed, 1414])
    effect = rng.normal(size=int(family.max())+1)[family]
    return {
        "seq2seq_rc": (3-x[:,::-1],4),
        "seq2site_family": (y,2),
        "seq2site_A": ((x==0).astype(int),2),
        "seq2expression_gc": (gc,0),
        "seq2expression_mixed": ((gc+effect)/np.sqrt(2.),0),
        "seq2function_proxy": ((gc+effect>0).astype(int),2),
    }


def predict(x, y, k, train, nn, weights):
    yield "1nn", y[nn]
    if k==4:
        raw = np.eye(k)[y[train]].reshape(len(train),-1)
        yield "kernel", (weights @ raw).reshape(len(x),-1,k).argmax(-1)
        yield "lookup", lookup(x[train,::-1], y[train], x[:,::-1], k)
    elif k==2:
        yield "kernel", (weights @ (2.*y[train]-1.)>0).astype(int)
        if y.ndim==2:
            yield "lookup", lookup(x[train], y[train], x, k)
    else:
        yield "kernel", weights @ y[train]
        coef = np.linalg.lstsq(design(x[train]),y[train],rcond=None)[0]
        yield "gc_ols", design(x) @ coef


def panel(src, seed, rate):
    with np.load(src/"panel.npz") as p:
        x, y, family = (p[k] for k in ("x","y","family"))
    labels = targets(x,y,family,seed)
    feat = np.eye(4,dtype=np.float32)[x].reshape(len(x),-1)
    sim = feat @ feat.T
    kernel = np.exp(15.*(sim.astype(float)/x.shape[1]-1.))
    dna = {i:"".join("ACGT"[j] for j in v) for i,v in enumerate(x)}
    for method in METHODS:
        path = src/f"{method}.tsv"
        with path.open() as f:
            fold = list(csv.DictReader(f,delimiter="\t"))
        np.testing.assert_array_equal([int(r["index"]) for r in fold],np.arange(len(x)))
        roles = np.array([r["role"] for r in fold])
        np.testing.assert_array_equal(roles=="zsv",family>=800)
        counts = integrity(dna,dict(enumerate(family)),dict(enumerate(roles)))
        tr = np.flatnonzero(roles=="train")
        nn = tr[sim[:,tr].argmax(1)]
        np.testing.assert_array_equal(nn,[int(r["neighbor"]) for r in fold])
        weights = np.linalg.solve(kernel[np.ix_(tr,tr)]+.01*np.eye(len(tr)),kernel[tr]).T
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        for task,(truth,k) in labels.items():
            for model,pred in predict(x,truth,k,tr,nn,weights):
                scores = {}
                for role in ("train","val","test","zsv"):
                    a,b = truth[roles==role],pred[roles==role]
                    scores[role] = macro_f1(a,b,k) if k else float(np.mean((a-b)**2))
                yield dict(seed=seed, rate=rate, method=method, model=model, task=task,
                           metric="macro_f1" if k else "mse", train_n=len(tr),
                           **metrics(**scores,loss=k==0), **counts, fold_sha256=sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    for seed in range(401,406):
        for rate in (.1,.25,.4):
            rows.extend(panel(args.stress/f"{seed}_{rate}",seed,rate))
            print(seed,rate,len(rows),flush=True)
    save(args.out,rows,stress=str(args.stress),penalty=.01,methods=METHODS)
