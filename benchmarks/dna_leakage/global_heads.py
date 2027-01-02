"""Exposure intervention under matched global CNN training criteria."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from controls import macro_f1
from matched import TARGET, LIMIT, preflight
from train_probe import WIDTH, make_panel, partition
from zsv import save,metrics

ARMS = {"mask":(1.,0.),"base":(0.,1.),"shared025":(1.,.25),"shared1":(1.,1.),
        "shared4":(1.,4.),"noise":(1.,1.),"separate":(1.,1.)}
ROLES = ("train","val","test","external")


class GlobalCNN(nn.Module):
    def __init__(self,separate):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv1d(4,16,5,padding=2),nn.ReLU(),
                                    nn.Conv1d(16,12,3,padding=1),nn.ReLU(),
                                    nn.Flatten(),nn.Linear(12*WIDTH,512),nn.ReLU())
        self.aux = copy.deepcopy(self.encode) if separate else None
        self.head = nn.ModuleList(nn.Linear(512,2*WIDTH) for _ in range(2))

    def forward(self,x):
        x = x.transpose(1,2)
        h = self.encode(x)
        aux = self.aux(x) if self.aux is not None else h
        return torch.stack((self.head[0](h),self.head[1](aux)),1).reshape(len(x),2,2,WIDTH)


def run_arm(data,initial,seed,arm,folder,*,encoder=None,freeze=False,factory=None):
    torch.manual_seed(initial)
    model = GlobalCNN(arm=="separate") if factory is None else factory()
    if encoder is not None:
        model.encode.load_state_dict(encoder)
    if freeze:
        model.encode.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    order = np.random.default_rng([1457,seed])
    noise = np.random.default_rng([seed,1457,1])
    weights = ARMS[arm]
    active = [j for j in range(2) if weights[j]>0]
    x = torch.cat([data[r][0] for r in ROLES])
    y = torch.cat([data[r][1] for r in ROLES])
    n = [len(data[r][0]) for r in ROLES]
    if arm=="noise":
        y[:,1] = torch.from_numpy(noise.integers(2,size=y[:,1].shape))
    folder.mkdir()
    history,matched = [],False
    for epoch in range(1,LIMIT+1):
        model.train()
        for i in order.permutation(n[0]).reshape(-1,32):
            opt.zero_grad(set_to_none=True)
            out = model(x[i])
            loss = sum(weights[j]*nn.functional.cross_entropy(out[:,j],y[i,j]) for j in active)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite CNN loss")
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(x).argmax(2)
        stat = {j:metrics(*(macro_f1(t[:,j].numpy(),p[:,j].numpy(),2)
                    for t,p in zip(y.split(n),pred.split(n)))) for j in active}
        history.append(dict(epoch=epoch,scores=stat))
        tags = []
        if not matched and all(v["train"]>=TARGET for v in stat.values()):
            matched = True
            tags.append("matched")
        if epoch==LIMIT:
            tags.append("budget")
        for tag in tags:
            path = folder/(tag+".pt")
            torch.save(model.state_dict(),path)
            check = GlobalCNN(arm=="separate") if factory is None else factory()
            check.load_state_dict(torch.load(path,weights_only=True))
            check.eval()
            with torch.no_grad():
                if not torch.equal(check(x).argmax(2),pred):
                    raise ValueError("Readback mismatch")
            np.savez_compressed(folder/(tag+".npz"),pred=pred[:,active].numpy(),lengths=n)
            for j in active:
                yield dict(arm=arm,epoch=epoch,endpoint=tag,head=("mask","noise" if arm=="noise" else "base")[j],
                           **stat[j])
    (folder/"epochs.json").write_text(json.dumps(history))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows=[]
    for seed in range(14570,14575):
        panel = make_panel(seed)
        for exposure in (False,True):
            data = partition(panel,exposure)
            checks = preflight(data)
            for arm in ARMS:
                folder = args.out/f"{seed}_{int(exposure)}_{arm}"
                for r in run_arm(data,panel[-1],seed,arm,folder):
                    rows.append(dict(seed=seed,exposure=int(exposure),**checks,**r))
                print(folder.name,len(rows),flush=True)
    save(args.out,rows,torch=torch.__version__,target=TARGET,limit=LIMIT)


if __name__=="__main__":
    main()
