"""Fixed-order, external-assay liver comparison conditional on viewed families."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np
from intervention import verified
from liver_panel import ROLES,ARMS
from external_fit import dataset,transform,gate,kin
from external_extend import expanded
from tissue_data import check
from zsv import save

INPUT="7995054d1481e62d3072987f794908ecd20c7658974bcfd32a5bbe57d3b9620b"
SEEDS=(158210,158211)


def assignment(data,rows,source,order,arm,n):
    pool=np.random.default_rng(order).permutation(data[source+"_pool"])
    allowed=set(data[source+"_"+arm])
    tr=np.array([i for i in pool if i in allowed][:n],dtype=int)
    if len(tr)<n:
        return None
    q=dict(train=tr)
    q.update({k:data[source+"_"+k] for k in ROLES})
    blocks={}
    for role,idx in q.items():
        current={rows[i]["block"] for i in idx}
        if len(current)!=len(idx) or len(current)==0:
            raise ValueError("Invalid role")
        for prior,other in blocks.items():
            if prior=="train" and role in ("val","test") and arm!="family":
                continue
            if current&other:
                raise ValueError("Block overlap "+role+" "+prior)
        blocks[role]=current
    return q


def labels(data,source,q,subset):
    target="mouse" if source=="human" else "human"
    out={}
    for role,idx in q.items():
        sp=source if role in ("train","source_val") else target
        y=data[sp+"_labels"][idx]
        if subset=="male":
            y=y[:,data[sp+"_male"]]
        if y.ndim!=3 or y.size==0 or not np.isin(y,[0,1]).all():
            raise ValueError("Missing or invalid call")
        out[role]=y.astype(float)
    return out


def evaluate(y,p):
    from scipy.stats import rankdata
    flat=y.reshape(len(y),-1)
    if len(flat)!=len(p) or not np.isfinite(p).all():
        raise ValueError("Invalid prediction")
    err=((p[:,None]-flat)**2).mean(0)
    ranks=rankdata(p)
    pos=flat.sum(0)
    den=pos*(len(flat)-pos)
    numer=ranks@flat-pos*(pos+1)/2
    auc=np.divide(numer,den,out=np.full_like(pos,np.nan),where=den>0)
    return err.reshape(y.shape[1:]),auc.reshape(y.shape[1:])


def metrics(obs,pred,mu):
    result={}
    per=[]
    for role,y in obs.items():
        loss,auc=evaluate(y,pred[role])
        result[role]=loss.mean()
        result[role+"_auc"]=auc.mean()
        result[role+"_null"]=np.square(y-mu).mean()
        result[role+"_rate"]=y.mean()
        for i,j in np.ndindex(loss.shape):
            per.append(dict(role=role,unit_in_subset=i,technical=j,brier=loss[i,j],auc=auc[i,j],
                            null=np.square(y[:,i,j]-mu).mean()))
    result.update(gap=result["zsv"]-result["val"],test_gap=result["zsv"]-result["test"],
                  pass_skill=int(gate(result)))
    return result,per


def fit(x,q,obs,seed,folder):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    ids=np.unique(np.concatenate(list(q.values())))
    local={k:np.searchsorted(ids,idx) for k,idx in q.items()}
    y=obs["train"].mean(axis=(1,2))
    t=local["train"]
    xx=transform(x[ids],t,False)
    if not np.isfinite(xx).all() or y.std()<=0 or x.shape[1]!=261:
        raise ValueError("Invalid covariates or target")
    xx=torch.tensor(xx,dtype=torch.float32)
    yy=torch.tensor((y-y.mean())/y.std(),dtype=torch.float32)
    model=nn.Sequential(nn.Linear(261,128),nn.ReLU(),nn.Linear(128,1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    best=np.inf
    history=[]
    checkpoint={}
    states={}
    for epoch in range(1,51):
        optimizer.zero_grad(set_to_none=True)
        loss=((model(xx[t]).flatten()-yy)**2).mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            p=(model(xx).flatten()*float(y.std())+float(y.mean())).clamp(0,1).numpy().astype(float)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite prediction")
        # Save trajectories, but consult only source validation to choose the checkpoint.
        traj={k:np.square(p[local[k],None,None]-obs[k]).mean() for k in local}
        history.append([epoch,*traj.values()])
        for name,keep in (("selected",traj["source_val"]<best),("last",epoch==50)):
            if keep:
                checkpoint[name]=epoch,p
                states[name]={k:v.detach().clone() for k,v in model.state_dict().items()}
        best=min(best,traj["source_val"])
    folder.mkdir()
    torch.save(dict(**states,mu=float(y.mean()),sd=float(y.std()),seed=seed),folder/"states.pt")
    np.savez_compressed(folder/"predictions.npz",ids=ids,history=np.array(history),**local,
                        **{k:p for k,(epoch,p) in checkpoint.items()})
    for name,(epoch,p) in checkpoint.items():
        rec,donors=metrics(obs,{k:p[v] for k,v in local.items()},y.mean())
        yield dict(stage=name,epoch=epoch,**rec),donors


def write(path,rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def prepare(root,panel):
    m,_=verified(panel)
    if m["scores_sha256"]!=INPUT:
        raise ValueError("Unexpected liver inputs")
    check(panel/"inputs.npz",m["arrays"],"sha256")
    with np.load(panel/"inputs.npz") as f:
        data=dict(f)
    rows,_,x,_=dataset(root,"tissue_mlp")
    r,_,z,_=expanded(root,"cad")
    if r!=rows:
        raise ValueError("Mismatched features")
    features={"gc_cpg":np.pad(x[:,:2],((0,0),(0,259))),"explicit":x,
              "cad":np.pad(z,((0,0),(0,5)))}
    return data,rows,features


def run(root,panel,out):
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data,rows,features=prepare(root,panel)
    schedule=[]
    attempts=[]
    for source in ("human","mouse"):
        for n in (550,525):
            for arm in ARMS:
                q=assignment(data,rows,source,155400,arm,n)
                key=dict(source=source,n=n,method=arm)
                attempts.append(dict(**key,available=len(data[source+"_"+arm]),
                                     status="infeasible" if q is None else "ok"))
                if q is None:
                    continue
                ids=np.concatenate(list(q.values()))
                if any(not np.isfinite(x[ids]).all() for x in features.values()):
                    raise ValueError("Incomplete feature matrix")
                for subset in ("all","male"):
                    obs=labels(data,source,q,subset)
                    if obs["train"].mean(axis=(1,2)).std()<=0:
                        raise ValueError("No learning signal")
                    schedule.append((dict(**key,subset=subset),q,obs))
    out.mkdir()
    write(out/"attempts.tsv",attempts)
    records=[]
    individual=[]
    for key,q,obs in schedule:
        for model,x in features.items():
            for seed in SEEDS:
                info=dict(**key,model=model,seed=seed)
                name="_".join(map(str,info.values()))
                for r,donors in fit(x,q,obs,seed,out/name):
                    exposure={k+"_kin":kin(rows,q,q["train"],k) for k in ("val","test","zsv")}
                    records.append(dict(**info,**exposure,**r))
                    individual.extend(dict(**info,stage=r["stage"],**v) for v in donors)
        print(key,len(records),flush=True)
    write(out/"individual.tsv",individual)
    save(out,records,order=155400,seeds=SEEDS,panel=INPUT,train_eligibility="restricted original assignment",
         method="single-output liver probability, 50 full batch steps, 261 features padded, AdamW, source-selected and last")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("root","panel","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
