"""Paired NT-v2 frozen and end-to-end readouts on the original 300-base benchmark."""
import argparse
import csv
import hashlib
from pathlib import Path
import time

import numpy as np
from external_fit import report, ROLES
from frozen_tissue import nt_components, nt_tokens, RC, NT
from intervention import verified
from nt_seed_audit import read_features
from quantitative_fit import membership
from quantitative_grid import locked, plan
from reciprocal_heads import schedule
from reciprocal_outputs import per_output
from tissue_data import ASSAYS, TISSUES
from tissue_fit import MODES, select
from tissue_rebuild import GROUPS
from zsv import save, source_revision

INITIAL=1559
HEAD=15520
EPOCHS=20
BATCH=25
FILTERS=("family","hf_w7_t25")
ORIGINS=("pretrained","random")


def strand_tokens(sequences,vocab):
    return np.array([[nt_tokens(s,vocab),nt_tokens(s.translate(RC)[::-1],vocab)] for s in sequences],
                    dtype=np.int64)


def pooled(encoder,tokens):
    import torch
    if tuple(tokens.shape[1:])!=(2,51):
        raise ValueError("Both input orientations required")
    x=tokens.reshape(-1,51)
    h=encoder(x,attention_mask=torch.ones_like(x)).last_hidden_state
    return h[:,1:].mean(1).reshape(len(tokens),2,-1).mean(1)


def model_head():
    from torch import nn
    return nn.Sequential(nn.LayerNorm(512,elementwise_affine=False),nn.Linear(512,128),nn.ReLU(),
                         nn.Linear(128,8))


def checksum(module):
    h=hashlib.sha256()
    for k,v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source_targets(y,tr,cols):
    obs=y[tr][:,cols]
    mu=obs.mean(0)
    sd=obs.std(0)
    if not (sd>0).all() or not np.isin(obs,[0,1]).all():
        raise ValueError("Missing classes in training")
    return mu,sd,(obs-mu)/sd


def allocation(slot):
    if slot==0:
        return ORIGINS,HEAD
    if not 20<=slot<len(schedule()):
        raise ValueError("Expected pilot slot zero or a paired refit")
    draw,_,seed=schedule()[slot]
    if draw!=slot-20:
        raise ValueError("Unexpected draw index")
    return ("pretrained",),seed


def epoch_order(size,epochs,seed=HEAD):
    rng=np.random.default_rng([seed,1524])
    return np.stack([rng.permutation(size) for _ in range(epochs)])


def table(file,rows):
    with file.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fit(encoder,x,y,q,mode,tune,device,tag,out,epochs=EPOCHS,batch=BATCH,*,pool=pooled,
        order_seed=None,encoder_seed=INITIAL,epoch_predictions=None):
    import torch
    if mode not in MODES or out.exists() or epochs<1 or batch<1:
        raise ValueError("Invalid run")
    ids,local=membership(q,len(y))
    cols=select(mode)
    y=y[ids]
    tr=local["train"]
    mu,sd,t=source_targets(y,tr,cols)
    target=torch.tensor(t,dtype=torch.float32,device=device)
    x=torch.as_tensor(x[ids],dtype=torch.long,device=device)
    encoder.requires_grad_(tune).to(device)
    initial=checksum(encoder)
    head_seed=tag.get("seed",HEAD)
    torch.manual_seed(head_seed)
    head=model_head().to(device)
    start_head=checksum(head)
    opt=[dict(params=head.parameters(),lr=.001)]
    if tune:
        opt.append(dict(params=encoder.parameters(),lr=3e-5))
    optimizer=torch.optim.AdamW(opt,weight_decay=.01,foreach=False)
    encoder.eval()
    frozen=None
    if not tune:
        with torch.no_grad():
            frozen=torch.cat([pool(encoder,v) for v in x.split(batch)])
    def predict():
        encoder.eval()
        head.eval()
        with torch.no_grad():
            if frozen is not None:
                values=head(frozen)[:,cols]
            else:
                values=torch.cat([head(pool(encoder,v))[:,cols] for v in x.split(batch)])
        pred=(values.cpu().numpy().astype(float)*sd+mu).clip(0,1)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite predictions")
        return pred

    orders=epoch_order(len(tr),epochs,head_seed if order_seed is None else order_seed)
    data,chosen,best,states={}, {}, {}, {}
    trace,metrics,individual=[],[],[]
    assays=[a for a in ASSAYS if mode in (a,"shared")]
    for epoch,order in enumerate(orders,1):
        head.train()
        encoder.train(tune)
        for i in range(0,len(order),batch):
            j=order[i:i+batch]
            optimizer.zero_grad(set_to_none=True)
            z=frozen[tr[j]] if frozen is not None else pool(encoder,x[tr[j]])
            loss=(head(z)[:,cols]-target[j]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
        pred=predict()
        if epoch_predictions is not None:
            epoch_predictions.append(pred.copy())
        for j,a in enumerate(assays):
            values=pred[:,4*j:4*j+4]
            obs=y[:,select(a)]
            stats=report(obs,values,obs[tr].mean(0),local)
            trace.append(dict(epoch=epoch,assay=a,**stats))
            if stats["source_val"]<best.get(a,np.inf):
                best[a]=stats["source_val"]
                chosen[a]=epoch
                data[a+"_selected"]=values.copy()
            if epoch==epochs:
                data[a+"_last"]=values.copy()
        states={e:s for e,s in states.items() if e in chosen.values()}
        if epoch in chosen.values() or epoch==epochs:
            def snapshot(m):
                return {k:v.detach().to("cpu",copy=True) for k,v in m.state_dict().items()}
            states[epoch]=dict(head=snapshot(head),encoder=snapshot(encoder) if tune else {})
        print(tag["source"],tag["method"],mode,tag["origin"],"tune",tune,epoch,epochs,flush=True)
    final=checksum(encoder)
    if (initial==final)==tune:
        raise ValueError("Backbone update check failed")
    out.mkdir()
    torch.save(dict(states=states,epochs=chosen,final_epoch=epochs,cols=cols,mu=torch.tensor(mu),
                    sd=torch.tensor(sd),origin=tag["origin"],tune=tune,encoder_seed=encoder_seed,head_seed=head_seed),
               out/"states.pt")
    del states,optimizer
    saved=torch.load(out/"states.pt",map_location="cpu",weights_only=True)
    for epoch,weights in saved["states"].items():
        if tune:
            encoder.load_state_dict(weights["encoder"])
        head.load_state_dict(weights["head"])
        pred=predict()
        for j,a in enumerate(assays):
            for stage,e in (("selected",chosen[a]),("last",epochs)):
                if e!=epoch:
                    continue
                values=data[a+"_"+stage]
                np.testing.assert_allclose(values,pred[:,4*j:4*j+4],rtol=0,atol=1e-6)
                obs=y[:,select(a)]
                record=dict(**tag,mode=mode,assay=a,epoch=epoch,stage=stage,
                            **report(obs,values,obs[tr].mean(0),local))
                metrics.append(record)
                for r in per_output(record,obs,values,local):
                    individual.append(dict(**r,stage=stage,origin=tag["origin"],tune=int(tune)))
    if len(metrics)!=2*len(assays):
        raise ValueError("Incomplete checkpoint replay")
    table(out/"history.tsv",trace)
    table(out/"tissues.tsv",individual)
    np.savez_compressed(out/"predictions.npz",ids=ids,**local,**data)
    return metrics,dict(start_encoder=initial,final_encoder=final,start_head=start_head,
                        supervised_parameters=sum(v.numel() for v in head.parameters()),
                        backbone_parameters=sum(v.numel() for v in encoder.parameters() if v.requires_grad),
                        order_sha256=hashlib.sha256(orders.astype("<i8").tobytes()).hexdigest())


def encoder_inputs(root,baseline,rows,origin):
    import torch
    if origin not in ORIGINS:
        raise ValueError("Unknown NT initialization")
    torch.manual_seed(INITIAL)
    model,vocab=nt_components(root/"input/nt",origin=="random")
    tokens=strand_tokens([r["dna"] for r in rows],vocab)
    _,g,ref,_=read_features(root,baseline,str(INITIAL) if origin=="random" else origin,None)
    ids=np.asarray(g["mouse"]["source_val"][:12])
    with torch.no_grad():
        values=pooled(model,torch.from_numpy(tokens[ids])).numpy()
    np.testing.assert_allclose(values,ref[ids],atol=5e-4,rtol=5e-4)
    return model,tokens,float(np.max(np.abs(values-ref[ids])))


def run(root,mapping,baseline,source,out,slot=0,*,encoder_spec=NT,initialize=encoder_inputs,pool=pooled):
    import torch
    source_revision()
    if not torch.cuda.is_available():
        raise RuntimeError("The matched pilot requires a scheduled GPU")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    gpu=torch.cuda.get_device_name()
    print("Device",gpu,flush=True)
    cohort=locked(root,mapping,baseline/"heads_nt_random")
    rows=cohort[0]
    y=np.array([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in rows],float)
    starts,head_seed=allocation(slot)
    plans=[(tag,q) for tag,q in plan(cohort,slot) if tag["source"]==source and tag["method"] in FILTERS]
    if len(plans)!=2 or any(t["seed"]!=head_seed or len(q["train"])!=550 for t,q in plans) or (out/"manifest.json").exists():
        raise ValueError("Wrong pilot or completed run")
    out.mkdir(exist_ok=True)
    results,head,order,origins=[],set(),set(),{}
    for origin in starts:
        for tag,q in plans:
            for mode in MODES:
                for tune in (False,True):
                    path=out/f"{origin}_{tag['method']}_{mode}_{int(tune)}"
                    detail=dict(**tag,origin=origin,tune=int(tune))
                    if not path.exists():
                        started=time.monotonic()
                        model,tokens,error=initialize(root,baseline,rows,origin)
                        metrics,info=fit(model,tokens,y,q,mode,tune,"cuda",detail,path,pool=pool)
                        del model
                        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}
                        save(path,metrics,**info,files=files,gpu=gpu,torch=torch.__version__,graph=GROUPS,
                             assignment_source=cohort[-1],encoder=encoder_spec,epochs=EPOCHS,batch=BATCH,
                             updates=EPOCHS*(len(q["train"])//BATCH),encoder_overlap=error,
                             seconds=time.monotonic()-started)
                    m,observed=verified(path)
                    if (m["gpu"]!=gpu or m["graph"]!=GROUPS or m["assignment_source"]!=cohort[-1]
                            or m["batch"]!=BATCH or m["epochs"]!=EPOCHS or m["encoder"]!=encoder_spec
                            or m["torch"]!=torch.__version__ or len(observed)!=(4 if mode=="shared" else 2)):
                        raise ValueError("Resume mismatch")
                    for name in ("history.tsv","states.pt","predictions.npz","tissues.tsv"):
                        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=m["files"][name]:
                            raise ValueError("Run artifact mismatch")
                    for r in observed:
                        if r["mode"]!=mode or any(str(v)!=r[k] for k,v in detail.items()):
                            raise ValueError("Changed fit pairing")
                    head.add(m["start_head"])
                    order.add(m["order_sha256"])
                    origins.setdefault(origin,set()).add(m["start_encoder"])
                    results.extend(observed)
                    if len(head)!=1 or len(order)!=1 or len(origins[origin])!=1:
                        raise ValueError("Unpaired initialization or order")
    if len(results)!=32*len(starts) or origins.get("random")==origins["pretrained"]:
        raise ValueError("Incomplete or duplicated modes")
    save(out,results,gpu=gpu,encoder=encoder_spec,graph=GROUPS,assignment_source=cohort[-1],epochs=EPOCHS,
         batch=BATCH,source=source,encoder_seed=INITIAL,head_seed=head_seed,slot=slot,
         note="One paired allocation. Training corpus exposure unknown.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","baseline","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--slot",type=int,default=0)
    p.add_argument("--source",choices=("mouse","human"),required=True)
    run(**vars(p.parse_args()))
