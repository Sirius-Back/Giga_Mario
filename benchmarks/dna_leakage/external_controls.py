"""Factorial diagnostic of ordinary relatives vs invalid external contamination."""
import argparse
from pathlib import Path

import numpy as np

from controls import design
from zsv import integrity, metrics, save

SEEDS=range(165400,165420)
TASKS=("seq2site","seq2seq","seq2expression","seq2function_proxy")
MODES=("rule","family","mixed")
EXTERNAL=("clean","relative","copy")
ROLES=("train","val","test","zsv")


def draw(seed,n=256):
    if n<16 or n%2:
        raise ValueError("Use an even number of at least 16 queries per block")
    rng=np.random.default_rng([1654,seed,0])
    # Independent parent blocks for ordinary, external, replacements, and background.
    x=rng.integers(4,size=(7*n,64))
    family=np.arange(len(x))
    for j in range(2):
        parent=slice(j*n,(j+1)*n)
        child=slice((5+j)*n,(6+j)*n)
        change=rng.random((n,64))<.1
        while not change.any(1).all():
            bad=~change.any(1)
            change[bad]=rng.random((sum(bad),64))<.1
        x[child]=(x[parent]+change*rng.integers(1,4,change.shape))%4
        family[child]=family[parent]
    return x,family


def labels(x,family,seed):
    gc=(design(x)[:,1]-32)/4
    for j,task in enumerate(TASKS):
        rng=np.random.default_rng([1654,seed,1,j])
        if task=="seq2expression":
            effect=rng.normal(size=len(x))[family]
            yield task,gc,None,(gc,effect,gc+.5*effect)
            continue
        if task=="seq2function_proxy":
            feature=(gc>=0).astype(int)[:,None]
            rule,k=feature,2
        elif task=="seq2site":
            feature=x
            rule,k=(x==0).astype(int),2
        else:
            feature=x[:,::-1]
            rule,k=3-feature,4
        code=rng.integers(k,size=feature.shape)[family]
        mask=(rng.random(feature.shape)<.125)[family]
        alternatives=(rule+mask*rng.integers(1,k,size=feature.shape)[family])%k
        yield task,feature,k,tuple(np.eye(k)[y] for y in (rule,code,alternatives))


def split(n,ordinary,external):
    if ordinary not in ("absent","present") or external not in EXTERNAL:
        raise ValueError("Unknown intervention")
    first=np.arange(n)+(0 if ordinary=="present" else 2*n)
    second=np.arange(3*n,4*n)
    if external!="clean":
        second[::2]=np.arange(0,n,2)+(n if external=="relative" else 6*n)
    return (np.r_[first,second,4*n:5*n],np.arange(5*n,5*n+n//2),
            np.arange(5*n+n//2,6*n),np.arange(6*n,7*n))


def check(parts,dna,family,ordinary,external):
    # Role-local identities allow an exact-copy negative control to keep both records.
    roles={ (role,i):role for role,idx in zip(ROLES,parts) for i in idx }
    info=integrity({r:dna[r[1]] for r in roles},{r:family[r[1]] for r in roles},roles,
                   require_clean=external=="clean")
    for role,idx in zip(ROLES[1:],parts[1:]):
        z=role=="zsv"
        size=len(idx)
        kin=size//2 if z and external!="clean" else size if not z and ordinary=="present" else 0
        copies=size//2 if z and external=="copy" else 0
        if (info[role+"_n"],info[role+"_kin"],info[role+"_exact_rc"])!=(size,kin,copies):
            raise ValueError("Unexpected overlap")
    return info


def predict(feature,y,k,tr,nn,near):
    """Fit on training examples only. Neither family labels nor split names enter the readout."""
    if k is None:
        x=np.column_stack((np.ones(len(feature)),feature))
        base=x@np.linalg.lstsq(x[tr],y[tr],rcond=None)[0]
        return base,base+near*(y[nn]-base[nn])
    counts=np.zeros((4,k))
    np.add.at(counts,feature[tr].ravel(),y[tr].reshape(-1,k))
    denom=counts.sum(1,keepdims=True)
    table=np.divide(counts,denom,out=np.full((4,k),1/k),where=denom>0)
    base=table[feature]
    use=near[:,None] & (feature==feature[nn])
    return base,np.where(use[:,:,None],y[nn],base)


def losses(y,p,k):
    sq=(y-p)**2
    return sq if k is None else sq.sum(-1).mean(-1)/(2 if k==2 else 1)


def experiment(seed,n=256):
    x,family=draw(seed,n)
    dna=["".join("ACGT"[j] for j in row) for row in x]
    matrix=np.eye(4,dtype=np.float32)[x].reshape(len(x),-1)
    sim=matrix@matrix.T
    targets=list(labels(x,family,seed))
    for ordinary in ("absent","present"):
        for external in EXTERNAL:
            parts=split(n,ordinary,external)
            info=check(parts,dna,family,ordinary,external)
            tr=parts[0]
            nn=tr[sim[:,tr].argmax(1)]
            near=sim[np.arange(len(x)),nn]>=48
            for task,feature,k,variants in targets:
                for mode,y in zip(MODES,variants):
                    null=losses(y,y[tr].mean(0),k)
                    for model,pred in zip(("shared_rule","rule_memory"),predict(feature,y,k,tr,nn,near)):
                        err=losses(y,pred,k)
                        scores=metrics(*(float(err[idx].mean()) for idx in parts),loss=True)
                        means={"null_"+role:float(null[idx].mean()) for role,idx in zip(ROLES,parts)}
                        learned=int(all(scores[r]<means["null_"+r] for r in ("val","test")))
                        yield dict(seed=seed,task=task,signal=mode,model=model,ordinary=ordinary,
                                   external=external,valid_zsv=int(external=="clean"),train_n=len(tr),
                                   metric="mse" if k is None else "brier",**info,**scores,**means,
                                   abs_gap=abs(scores["gap"]),abs_test_gap=abs(scores["test_gap"]),
                                   learned=learned)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out
    out.mkdir(parents=True,exist_ok=False)
    save(out,[r for seed in SEEDS for r in experiment(seed)],seeds=list(SEEDS),
         note="Only clean rows provide ZSV. Relative and copy rows are invalid diagnostic controls.")
