"""Explore development-only selection with source skill recorded for both heads."""
import argparse
from pathlib import Path
import numpy as np
from intervention import verified
from tissue_data import ASSAYS
from tissue_fit import net,features,inputs,sets,scores,select,MODES
from tissue_groups import DIRECTIONS
from tissue_small import screen,groups
from tissue_regularize import choose
from zsv import save


def path_predictions(x,y,tr,mode,seed):
    import torch
    torch.manual_seed(seed)
    xx=torch.tensor(features(x,tr),dtype=torch.float32)
    cols=select(mode)
    yy=torch.tensor(y[tr][:,cols],dtype=torch.float32)
    mu=yy.mean(0)
    sd=yy.std(0,unbiased=False)
    yy=(yy-mu)/sd
    model=net()
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    hist=np.full((50,*y.shape),np.nan,dtype=np.float32)
    for i in range(len(hist)):
        opt.zero_grad(set_to_none=True)
        loss=((model(xx[tr])[:,cols]-yy)**2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            hist[i][:,cols]=(model(xx)[:,cols]*sd+mu).clamp(0,1).numpy()
    return hist


def checkpoints(hist,y,q,mode):
    for a in ASSAYS:
        if mode not in ("shared",a):
            continue
        cols=select(a)
        for selection in ("source_val","val"):
            i=choose(hist[:,:,cols],q,y[:,cols],selection)
            rec,=scores(y,hist[i].astype(float),q,a)
            yield dict(selection=selection,epoch=i+1,
                       skill=1-rec["source_val"]/rec["source_val_null"],**rec)


def run(root,out):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    out.mkdir()
    results=[]
    for j in range(5):
        meta,rows,x,y=inputs(root,j)
        for n,hf in ((425,"hf_w7_t60"),(125,"hf_w7_t25")):
            for arm in ("naive","family",hf):
                path=root/f"groups/{j}/{arm}"
                g=groups(root,j,arm,meta)
                for k,sp in enumerate(DIRECTIONS):
                    if n==125:
                        info,tr=screen(rows,sp,g,15380+j*2+k)
                        np.testing.assert_array_equal(np.load(root/"small"/f"{j}_{sp}_{arm}/indices.npy"),tr)
                    else:
                        with np.load(path/"training.npz") as f:
                            tr=f[sp]
                    q=sets(rows,sp,tr)
                    seed=15210+2*j+k
                    for mode in MODES:
                        hist=path_predictions(x,y,tr,mode,seed)
                        if mode=="shared" and n==425 and arm!=hf:
                            f=root/"regularize"/f"{arm}_{j}_{sp}_reference.npy"
                            np.testing.assert_array_equal(hist[4::5],np.load(f)[:10])
                        chosen={}
                        for rec in checkpoints(hist,y,q,mode):
                            chosen[rec["assay"]+"_"+rec["selection"]]=hist[rec["epoch"]-1]
                            results.append(dict(panel=j,source=sp,method=arm,seed=seed,
                                                mode=mode,ntrain=n,**rec))
                        np.savez_compressed(out/f"{n}_{arm}_{j}_{sp}_{mode}.npz",**chosen)
        print(j,len(results),flush=True)
    save(out,results,cohort=meta["scores_sha256"],epochs=50,margin=.05,torch=torch.__version__)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
