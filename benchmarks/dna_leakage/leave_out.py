"""Exact row and family deletion for kernel ridge and 1-NN on paired data."""
from pathlib import Path
import argparse

import numpy as np

from controls import macro_f1
from stress import draw
from zsv import canonical, save


def omitted(family, mode):
    n = len(family)
    if mode == "row":
        return np.arange(n)[:,None]
    if mode == "family":
        mates = np.where((family[:,None]==family[None,:]) & ~np.eye(n,dtype=bool))
        if not np.array_equal(mates[0],np.arange(n)):
            raise ValueError("Expected pairs")
        second = mates[1]
    elif mode == "row_matched":
        second = np.array([next(j%n for j in range(i+1,i+n) if family[j%n]!=family[i])
                           for i in range(n)])
    else:
        raise ValueError(mode)
    return np.column_stack((np.arange(n),second))


def crossfit(k, y, removed, penalty):
    """Block deletion identity. Row i is scored by the fit without removed[i]."""
    n = len(y)
    inverse = np.linalg.inv(k[:n,:n]+penalty*np.eye(n))
    alpha = inverse @ y
    block = inverse[removed[:,:,None],removed[:,None,:]]
    correction = np.linalg.solve(block,alpha[removed])
    fitted = k @ alpha
    hat = k @ inverse
    return fitted - np.einsum("ij,ijk->ik",hat[np.arange(len(k))[:,None],removed],correction)


def nearest_index(s, removed):
    scores = s.copy()
    scores[np.arange(len(s))[:,None],removed] = -1
    return scores.argmax(axis=1)


def experiment(seed):
    x, y, group = draw(seed,.10,size=384)
    order = np.argsort(group,kind="stable")
    x,y,group = x[order],y[order],group[order]
    # One independent ZSV row and one independent test row per deletion fit.
    n = 256
    if len(set(group[:n]) & set(group[n:])) or len(set(group[n:2*n]) & set(group[2*n:])):
        raise ValueError("Related holdout")
    if len({canonical("".join("ACGT"[j] for j in row)) for row in x}) != len(x):
        raise ValueError("Exact duplicate")
    feat = np.eye(4)[x].reshape(len(x),-1)
    sim = feat@feat[:n].T
    # In the mixed control a known local rule determines the first 80 positions.
    # An additional contaminated query is copied from a retained training record.
    for mode in ("row","row_matched","family"):
        idx = omitted(group[:n],mode)
        kept = np.ones((n,n),dtype=bool)
        kept[np.arange(n)[:,None],idx] = False
        for model in ("1nn","kernel_0.01","kernel_10"):
            omit = np.tile(idx,(3,1))
            if model=="1nn":
                pred = y[nearest_index(sim,omit)]
            else:
                kernel = np.exp(5*(sim/100.-1.))
                pred = (crossfit(kernel,2.*y[:n]-1,omit,float(model.split("_")[1]))>0).astype(int)
            for target in ("family","mixed"):
                truth, estimate = y.copy(),pred.copy()
                if target=="mixed":
                    truth[:,:80] = estimate[:,:80] = (x[:,:80]==0)
                val,test,zsv = [macro_f1(truth[i:i+n],estimate[i:i+n],2) for i in (0,n,2*n)]
                yield dict(seed=seed,mode=mode,model=model,task=target,n_fit=n-idx.shape[1],
                           kin=np.mean((kept & (group[:n,None]==group[None,:n])).any(axis=1)),
                           val=val,test=test,zsv=zsv,gap=val-zsv,test_gap=test-zsv)
        # Explicitly forbidden negative control, never used to estimate transfer.
        # Half the ZSV rows are copied from examples present in the corresponding fit.
        copied = np.array([next(j%n for j in range(i+5,i+n) if kept[i,j%n]) for i in range(n)])
        contaminated = np.arange(2*n,3*n)
        contaminated[::2] = copied[::2]
        check = sum(kept[i,j] for i,j in enumerate(contaminated) if j<n)
        if check != n//2:
            raise ValueError("Failed contamination control")
        val = macro_f1(y[:n], y[nearest_index(sim[:n],idx)], 2)
        test = macro_f1(y[n:2*n],y[nearest_index(sim[n:2*n],idx)],2)
        bad = macro_f1(y[contaminated], y[nearest_index(sim[contaminated],idx)],2)
        yield dict(seed=seed,mode=mode,model="1nn",task="invalid_50pct_copy",n_fit=n-idx.shape[1],
                   kin=np.mean((kept & (group[:n,None]==group[None,:n])).any(axis=1)),
                   val=val,test=test,zsv=bad,gap=val-bad,test_gap=test-bad)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out,[r for s in range(601,611) for r in experiment(s)],seeds=list(range(601,611)))


if __name__ == "__main__":
    main()
