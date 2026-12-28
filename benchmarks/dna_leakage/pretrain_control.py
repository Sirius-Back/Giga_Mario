"""Known-corpus transfer control for the paired global CNN."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from controls import macro_f1
from global_heads import GlobalCNN,run_arm
from intervention import verified
from matched import preflight
from train_probe import WIDTH,make_panel,partition
from zsv import save


def words(row):
    if row.ndim!=1 or len(row)<16 or row.min()<0 or row.max()>3:
        raise ValueError('Expected codes 0 through 3')
    row=row.astype(np.uint8,copy=False)
    return {s[i:i+16] for s in (row.tobytes(),(3-row[::-1]).tobytes()) for i in range(len(row)-15)}


def corpus(panel,seed,n=1024):
    forbidden=set()
    for seq in panel[:2]:
        for row in seq:
            forbidden.update(words(row))
    rng=np.random.default_rng([1467,seed])
    rows=[]
    for _ in range(10*n):
        if len(rows)==n:
            break
        row=rng.integers(4,size=WIDTH,dtype=panel[0].dtype)
        w=words(row)
        if not w&forbidden:
            rows.append(row)
            forbidden.update(w)
    if len(rows)!=n:
        raise ValueError('Corpus sampling exhausted')
    return np.stack(rows)


def pretrain(panel,seed,d):
    seq=corpus(panel,seed)
    x=torch.nn.functional.one_hot(torch.from_numpy(seq).long(),4).float()
    y=(x[:,:,0]>0).long()
    torch.manual_seed(panel[-1])
    model=GlobalCNN(False)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng=np.random.default_rng([1467,seed,1])
    trace=[]
    for epoch in range(20):
        model.train()
        for i in rng.permutation(len(seq)).reshape(-1,32):
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(x[i])[:,1],y[i])
            if not torch.isfinite(loss):
                raise ValueError("Invalid training loss")
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            trace.append(macro_f1(y.numpy(),model(x)[:,1].argmax(1).numpy(),2))
    path=d/f"source_{seed}.pt"
    torch.save(model.encode.state_dict(),path)
    np.savez_compressed(d/f"source_{seed}.npz",seq=seq,trace=trace)
    return torch.load(path,weights_only=True),dict(pretrain_f1=trace[-1],corpus=hashlib.sha256(seq.tobytes()).hexdigest())


def run(baseline,out):
    meta,old=verified(baseline)
    old={(int(r["seed"]),int(r["exposure"]),r["arm"],r["head"],r["endpoint"]):r for r in old}
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows=[]
    for seed in range(14570,14575):
        panel=make_panel(seed)
        state,info=pretrain(panel,seed,out)
        for exposure in (0,1):
            data=partition(panel,exposure)
            checks=preflight(data)
            for arm in ("mask","shared1"):
                for mode in ("scratch","frozen","tuned"):
                    folder=out/f"{seed}_{exposure}_{arm}_{mode}"
                    for r in run_arm(data,panel[-1],seed,arm,folder,
                                     encoder=None if mode=="scratch" else state,freeze=mode=="frozen"):
                        if mode=="scratch":
                            prior=old[seed,exposure,arm,r["head"],r["endpoint"]]
                            if any(abs(float(prior[k])-r[k])>1e-10 for k in ("epoch","train","val","zsv","test","gap")):
                                raise ValueError("Baseline failed to reproduce")
                        rows.append(dict(seed=seed,exposure=exposure,mode=mode,**info,**checks,**r))
                    print(folder.name,len(rows),flush=True)
    save(out,rows,baseline=meta["scores_sha256"],epochs=20,source_size=1024,exclude_word=16)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("baseline","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
