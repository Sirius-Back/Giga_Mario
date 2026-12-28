"""Locate where an annotated partner loses rank. Development data only."""
import argparse
from pathlib import Path
import numpy as np

from expression import arrays
from intervention import verified
from rna_graph import features, mutual
from zsv import save


def stats(sim,family):
    sim = sim.copy()
    n = len(sim)
    same = family[:,None]==family[None,:]
    if not np.all(same.sum(1)==2):
        raise ValueError("Expected one partner per row")
    np.fill_diagonal(same,False)
    np.fill_diagonal(sim,-np.inf)
    partner = sim[same]
    other = (~same)&(~np.eye(n,dtype=bool))
    rank = 1+(sim>partner[:,None]).sum(1)+.5*((sim==partner[:,None]).sum(1)-1)
    g = mutual(sim)
    joined = [g[i]==g[j] for i,j in zip(*np.where(same))]
    return dict(partner=partner.mean(),other=sim[other].mean(),median_rank=np.median(rank),
                top1=np.mean(rank==1),recovery=np.mean(joined),groups=len(set(g.values())))


def run(source,graph,out):
    import torch
    from torch.nn import functional as F
    from src.splits.vgae.model import ClassicVGAE
    torch.set_num_threads(2)
    meta,rows = verified(source)
    model,_ = verified(graph)
    if meta["scores_sha256"]!=model["source"]:
        raise ValueError("Graph source")
    results = []
    for c in ("dna","offset"):
        for j in range(5):
            _,dna,_,_,family,dev,_,_,_ = arrays(rows,c,j)
            x = torch.tensor(features([dna[i] for i in dev]),dtype=torch.float32)
            for k in range(1447,1450):
                path = graph/f"{c}_{j}"
                data = torch.load(path/f"gcn_{k}.pt",weights_only=True,map_location="cpu")
                net = ClassicVGAE(256,hidden_dim=64,latent_dim=16,dropout=.1)
                net.load_state_dict(data["model"])
                net.eval()
                e = data["edges"]
                with torch.no_grad():
                    mu,_,a = net.encode(x,e,torch.ones(e.shape[1]))
                    torch.testing.assert_close(mu,data["mu"])
                    layer = F.relu(net.conv1(x,a))
                    average = torch.sparse.mm(a,x)
                    twice = torch.sparse.mm(a,average)
                    isolated = net.encode(x,e[:,:0],torch.empty(0))[0]
                    def cosine(v):
                        z = F.normalize(v,dim=1)
                        return (z@z.T).numpy()
                    table = {name:cosine(v) for name,v in
                             (("k4",x),("avg",average),("avg2",twice),("project",isolated),
                              ("hidden",layer),("posterior",mu))}
                    table["skip"] = .5*(table["k4"]+table["posterior"])
                    with np.load(path/f"vgae_{k}.npz") as f:
                        np.testing.assert_array_equal(f["group"],list(map(str,mutual(table["posterior"]).values())))
                    for name,g in table.items():
                        results.append(dict(crop=c,panel=j,start=k,stage=name,**stats(g,family[dev])))
    out.mkdir(parents=True,exist_ok=False)
    save(out,results,graph=model["scores_sha256"],checkpoints=30)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","graph","out"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
