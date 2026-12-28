"""Known-answer domain transfer with fixed queries and nested labelled support."""
import argparse
from pathlib import Path
import numpy as np
from stress import hashfrag
from zsv import save,integrity,metrics

N=4096
Q=256
WIDTH=96


def design(x):
    strong=np.where(x[:,0]<2,1.,-1.)
    active=(x[:,1]==0)&(x[:,2]<2)
    weak=active*np.where(x[:,3]<2,1.,-1.)
    return np.column_stack((strong,weak))


def pools(x,rng):
    ordinary=rng.permutation(len(x))
    active=design(x)[:,1]!=0
    a,b=ordinary[active[ordinary]],ordinary[~active[ordinary]]
    k=min(128,len(a))
    selected=np.r_[np.column_stack((a[:k],b[:k])).ravel(),b[k:],a[k:]]
    return {"uniform":ordinary[:256],"coverage":selected[:256]}


def world(seed):
    rng,edit,pick,noise=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(4))
    src=rng.integers(4,size=(N+2*Q,WIDTH))
    query=src[:2*Q].copy()
    rate=np.where(np.arange(2*Q)%2,.35,.15)
    changes=edit.random((len(query),WIDTH-4))<rate[:,None]
    query[:,4:]=(query[:,4:]+changes*edit.integers(1,4,changes.shape))%4
    unseen=rng.integers(4,size=(Q,WIDTH))
    support=rng.integers(4,size=(2048,WIDTH))
    order=pools(support,pick)
    x=np.vstack((src,query,unseen,support))
    fam=np.arange(len(x))
    fam[len(src):len(src)+2*Q]=np.arange(2*Q)
    inherited=noise.normal(size=len(x))[fam]
    eps=.2*noise.normal(size=len(x))
    return x,fam,order,inherited,eps


def grouping(x,folder):
    # External families, replacements and support never enter grouping.
    dev=np.r_[0:N,N+2*Q:N+4*Q]
    order=np.random.default_rng(1483).permutation(len(dev))
    seq=["".join(np.array(list("ACGT"))[r]) for r in x[dev[order]]]
    inverse=np.argsort(order)
    yield "random",np.arange(len(dev))
    for word,threshold in ((7,25),(5,20)):
        for name,g in hashfrag(folder/f"w{word}",seq,word,(threshold,)):
            yield name,np.array([g[i] for i in inverse])
    # Here only, coordinates are aligned by construction.
    d=x[dev,4:]
    one=np.eye(4,dtype=np.float32)[d].reshape(len(d),-1)
    score=one[N:]@one[:N].T/(WIDTH-4)
    i,j=np.where(score>=.55)
    from windows import Components
    uf=Components(range(len(dev)))
    for a,b in zip(i,j):
        uf.link(int(a+N),int(b))
    yield "aligned55",np.array([uf.find(i) for i in range(len(dev))])
    yield "oracle",np.r_[0:N,0:2*Q]


def run(seed,out):
    d=out/str(seed)
    d.mkdir()
    x,fam,order,h,e=world(seed)
    base=N+2*Q
    val,test,zsv=(np.arange(base+i*Q,base+(i+1)*Q) for i in range(3))
    support=base+3*Q
    if len(set(fam))!=len(x)-2*Q:
        raise ValueError("Ancestry mismatch")
    strings=np.array(["".join(np.array(list("ACGT"))[r]) for r in x])
    f=design(x)
    mean=f@np.array([2.,.65])
    mean[base+Q:]=f[base+Q:]@np.array([2.,-.65])
    # Fixed-query regression, linear signal plus a nearest-source residual.
    one=np.eye(4,dtype=np.float32)[x[:,4:]].reshape(len(x),-1)
    queries=np.r_[val,test,zsv]
    sim=one[queries]@one[:base].T/(WIDTH-4)
    predictions=[]
    saved=dict(x=x,fam=fam,h=h,noise=e,mean=mean,**order)
    for name,g in grouping(x,d):
        removed=np.flatnonzero(np.isin(g[:N],g[N:]))
        if len(removed)>2*Q:
            # At equal sample size no fair matched replacement is possible.
            yield dict(panel=seed,method=name,status="insufficient_replacements",removed=len(removed))
            continue
        tr=np.arange(N)
        tr[removed]=N+np.arange(len(removed))
        saved[name]=tr
        score=sim[:,tr]
        nn=score.argmax(1)
        use=score.max(1)>=.55
        for sampling,o in order.items():
            for n in (0,16,64,256):
                adapt=support+o[:n]
                parts=[np.r_[tr,adapt],val,test,zsv]
                roles={i:k for k,q in zip(("train","val","test","zsv"),parts) for i in q}
                audit=integrity({i:strings[i] for i in roles},{i:fam[i] for i in roles},roles)
                if audit["val_exact_rc"] or audit["test_exact_rc"] or len(set(fam[adapt])&set(fam[queries])):
                    raise ValueError("Support or query collision")
                for scale,memory in ((0.,0),(0.,1),(1.,0),(1.,1)):
                    y=mean+scale*h+e
                    w=np.linalg.lstsq(f[tr],y[tr],rcond=None)[0]
                    target=w.copy()
                    u=f[adapt]
                    target+=np.linalg.solve(u.T@u+4*np.eye(2),u.T@(y[adapt]-u@w))
                    pred=f@w
                    pred[base+Q:]=f[base+Q:]@target
                    err=y[tr]-pred[tr]
                    if memory:
                        pred[queries]+=use*err[nn]
                        pred[tr]+=err
                    mse=lambda q:float(np.mean((pred[q]-y[q])**2))
                    result=metrics(*(mse(q) for q in parts),loss=True)
                    active=zsv[f[zsv,1]!=0]
                    predictions.append(pred[queries])
                    yield dict(panel=seed,method=name,status="ok",removed=len(removed),support=n,
                               sampling=sampling,effect=scale,memory=memory,source_n=N,labelled_active=int(sum(u[:,1]!=0)),
                               strong=target[0],weak=target[1],weak_correct=int(target[1]<0),
                               weak_error=(target[1]+.65)**2,strong_error=(target[0]-2.)**2,
                               oracle_z=np.mean((mean[zsv]-y[zsv])**2),null_z=np.mean((y[zsv]-y[tr].mean())**2),
                               active_z=mse(active),signal_z=np.mean((mean[zsv]-pred[zsv])**2),
                               **audit,**result)
    np.savez_compressed(d/"world.npz",predictions=predictions,**saved)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in range(14830,14850):
        rows.extend(run(seed,out))
        print(seed,len(rows),flush=True)
    save(out,rows,source=N,query=Q,weak=-.65,strong=2.,noise_sd=.2)
