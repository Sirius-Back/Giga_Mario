"""Paired site CNN controls on the same sequences and batches as global_heads."""
import argparse
from pathlib import Path

import torch
from torch import nn

from global_heads import run_arm
from matched import preflight
from train_probe import make_panel,partition
from zsv import save


def block(a,b):
    return nn.Sequential(nn.Conv1d(a,b,5,padding=2),nn.ReLU(),
                         nn.Conv1d(b,b,5,padding=2),nn.ReLU())


class UNet1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1,self.down2,self.middle=block(4,16),block(16,32),block(32,64)
        self.pool=nn.MaxPool1d(2)
        self.up2=nn.ConvTranspose1d(64,32,2,stride=2)
        self.up1=nn.ConvTranspose1d(32,16,2,stride=2)
        self.decode2,self.decode1=block(64,32),block(32,16)
        self.head=nn.Conv1d(16,4,1)

    def forward(self,x):
        a=self.down1(x.transpose(1,2))
        b=self.down2(self.pool(a))
        c=self.middle(self.pool(b))
        d=self.decode2(torch.cat((b,self.up2(c)),dim=1))
        e=self.decode1(torch.cat((a,self.up1(d)),dim=1))
        return self.head(e).reshape(len(x),2,2,x.shape[1])


class DilatedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Conv1d(4,32,5,padding=2)
        self.layers=nn.ModuleList(nn.Conv1d(32,32,3,padding=i,dilation=i) for i in (1,2,4,8,16))
        self.head=nn.Conv1d(32,4,1)

    def forward(self,x):
        h=self.project(x.transpose(1,2))
        for layer in self.layers:
            h=h+layer(torch.relu(h))
        return self.head(torch.relu(h)).reshape(len(x),2,2,x.shape[1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows=[]
    for seed in range(14570,14575):
        panel=make_panel(seed)
        for exposure in (0,1):
            data=partition(panel,exposure)
            checks=preflight(data)
            for arch,model in (("unet1d",UNet1D),("dilated_cnn",DilatedCNN)):
                for arm in ("base","mask","shared1"):
                    folder=out/f"{seed}_{exposure}_{arch}_{arm}"
                    for r in run_arm(data,panel[-1],seed,arm,folder,factory=model):
                        rows.append(dict(seed=seed,exposure=exposure,arch=arch,**checks,**r))
                    print(folder.name,len(rows),flush=True)
    save(out,rows,epochs=60,target=.995,torch=torch.__version__)


if __name__=="__main__":
    main()
