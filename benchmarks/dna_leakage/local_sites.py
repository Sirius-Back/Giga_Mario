"""Check inherited chr22 labels against the original labelling rule and a local CNN."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from audit import read_panel, read_assignments
from coordinates import load
from zsv import integrity, save


def rescan(x, motifs):
    """Vectorized forward-strand audit of the archived label definition."""
    hits = np.zeros_like(x, dtype=bool)
    for pwm in motifs:
        width = len(pwm)
        logp = np.log2(np.clip(pwm,1e-3,1.)/.25)
        scores = np.zeros((len(x),x.shape[1]-width+1))
        for j in range(width):
            scores += logp[j,x[:,j:j+scores.shape[1]]]
        rows,cols = np.where(scores >= .85*logp.max(1).sum())
        for j in range(width):
            hits[rows,cols+j] = True
    return hits


def threshold(truth, prob):
    """Maximize positive F1 over observed probability cutoffs, preferring higher ties."""
    p = prob.ravel()
    order = np.argsort(-p,kind="stable")
    tp = truth.ravel()[order].cumsum()
    f = 2*tp / (np.arange(1,len(tp)+1) + truth.sum())
    stops = np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
    return float(p[order[stops[np.argmax(f[stops])]]])


def models(x,y,train,dest):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    def network():
        return nn.Sequential(nn.Conv1d(4,32,7,padding=3),nn.ReLU(),
                             nn.Conv1d(32,32,7,padding=3),nn.ReLU(),
                             nn.Conv1d(32,32,7,padding=3),nn.ReLU(),nn.Conv1d(32,2,1))
    inputs = nn.functional.one_hot(torch.from_numpy(x),4).float().transpose(1,2).contiguous()
    labels = torch.from_numpy(y)
    def infer(model):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(b).softmax(1)[:,1] for b in inputs.split(64)]).numpy()
    for weighted in (False,True):
        init,batch = np.random.SeedSequence(1419).spawn(2)
        torch.manual_seed(int(init.generate_state(1)[0]))
        model = network()
        rng = np.random.default_rng(batch)
        weight = None
        if weighted:
            n0,n1 = torch.bincount(labels[train].flatten())
            weight = torch.tensor([1.,n0/n1])
        opt = torch.optim.Adam(model.parameters(),lr=.001)
        for _ in range(12):
            for b in torch.tensor(rng.permutation(train)).split(64):
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(inputs[b]),labels[b],weight=weight)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                loss.backward()
                opt.step()
        name = "weighted_cnn" if weighted else "cnn"
        path = dest/f"{name}.pt"
        torch.save(model.state_dict(),path)
        replay = network()
        replay.load_state_dict(torch.load(path,weights_only=True))
        score = infer(replay)
        np.testing.assert_array_equal(infer(model),score)
        np.save(dest/f"{name}.npy",score)
        yield name,score


def run(root,windows,out):
    from rare import describe
    from sklearn.metrics import average_precision_score
    out.mkdir(parents=True,exist_ok=False)
    script = root/"build_panel.py"
    if hashlib.sha256(script.read_bytes()).hexdigest() != "260670caa766b123f8711c67994176b559449d0da48135abb6c3b64ea5e0e141":
        raise ValueError("Expected corrected archive")
    path = root/"raw/jaspar_vertebrates_meme.txt"
    motifs = load(script).load_motifs(path)
    panel = "human_chr22_0.10"
    rec,_ = read_panel(root/"panels/human_chr22_damage_0.10.jsonl")
    x = np.array([["ACGT".index(c) for c in r["sequence"]] for r in rec.values()],dtype=np.int64)
    y = np.array([r["sites"] for r in rec.values()],dtype=np.int64)
    original = np.array([r["role"]=="original" for r in rec.values()])
    hit = rescan(x,motifs)
    np.testing.assert_array_equal(hit[original],y[original])
    mismatch = int(np.any(hit[~original]!=y[~original],axis=1).sum())
    rows = []
    for arm in ("component","random"):
        dest = out/arm
        dest.mkdir()
        split,groups = read_assignments(windows/f"{panel}_{arm}/split.csv")
        integrity({i:r["sequence"] for i,r in rec.items()},groups,split)
        idx = {r:np.flatnonzero([split[i]==r for i in rec]) for r in ("train","val","test","zsv")}
        predictions = {"rule":hit.astype(float)}
        predictions.update(models(x,y,idx["train"],dest))
        for name,p in predictions.items():
            cutoffs = {"fixed":.5}
            if name!="rule":
                cutoffs["val_f1"] = threshold(y[idx["val"]],p[idx["val"]])
            for policy,cut in cutoffs.items():
                scores = {}
                for r,q in idx.items():
                    scores[r] = describe(y[q],(p[q]>=cut).astype(float))
                    scores[r]["ap"] = average_precision_score(y[q].ravel(),p[q].ravel())
                for r,d in scores.items():
                    rows.append(dict(split=arm,model=name,policy=policy,threshold=cut,
                                     role=r,**d,gap=d["macro_f1"]-scores["zsv"]["macro_f1"]))
        print(arm,mismatch,len(rows),flush=True)
    save(out,rows,seed=1419,epochs=12,motifs=len(motifs),changed_rows=mismatch,
         original_rows=int(original.sum()),motif_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","windows","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    run(args.root,args.windows,args.out)
