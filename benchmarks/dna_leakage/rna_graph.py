"""Separate MGI annotation groups and sequence-only VGAE groups."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import itertools
import time

import numpy as np

from expression import main
from rna_panel import INPUTS
from windows import Components


@lru_cache(maxsize=1)
def mgi(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=INPUTS[path.name]:
        raise ValueError("MGI snapshot drift")
    by_symbol = defaultdict(set)
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            key = (r["NCBI Taxon ID"],r["Symbol"])
            if key[1] and r["DB Class Key"]:
                by_symbol[key].add((r["DB Class Key"],r["EntrezGene ID"]))
    return {k:next(iter(v))[0] for k,v in by_symbol.items() if len(v)==1}


def annotation(keys,lookup):
    counts = Counter(keys)
    return {i:"mgi_"+lookup[k] if k in lookup and counts[k]==1 else f"unmatched_{i}"
            for i,k in enumerate(keys)}


def features(dna):
    index = {"".join(s):i for i,s in enumerate(itertools.product("ACGT",repeat=4))}
    x = np.stack([np.bincount([index[s[i:i+4]] for i in range(len(s)-3)],minlength=256) for s in dna])
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def mutual(sim):
    sim = sim.copy()
    np.fill_diagonal(sim,-np.inf)
    nn = sim.argmax(1)
    groups = Components(range(len(nn)))
    for i,j in enumerate(nn):
        if nn[j]==i and sim[i,j]>0:
            groups.link(i,int(j))
    return {i:groups.find(i) for i in range(len(nn))}


def train(x,seed,dest):
    import torch
    import torch.nn.functional as F
    from src.splits.vgae.model import ClassicVGAE
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    sim = x@x.T
    np.fill_diagonal(sim,-np.inf)
    nn = np.argsort(-sim,kind="stable")[:,:4]
    pairs = sorted({tuple(sorted((i,int(j)))) for i,adj in enumerate(nn) for j in adj})
    edges = torch.tensor(pairs).T.contiguous()
    w = torch.ones(len(pairs))
    x = torch.tensor(x,dtype=torch.float32)
    adj = torch.zeros((len(x),len(x)),dtype=torch.bool)
    adj[edges[0],edges[1]] = True
    neg = torch.triu(~adj,diagonal=1)
    model = ClassicVGAE(256,hidden_dim=64,latent_dim=16,dropout=.1)
    opt = torch.optim.Adam(model.parameters(),lr=.01)
    log = []
    for epoch in range(1,21):
        model.train()
        out = model(x,edges,w)
        z,mu,s = (out[k] for k in ("z","mu","logstd"))
        logits = z @ z.T
        pos_loss = F.softplus(-logits[adj]).mean()
        neg_loss = F.softplus(logits[neg]).mean()
        kl = .5*(mu.square()+(2*s).exp()-1-2*s).mean()
        loss = .5*(pos_loss+neg_loss)+kl
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite VGAE loss")
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            mu = model.encode(x,edges,w)[0]
            emb = F.normalize(mu,dim=1)
            g = emb @ emb.T
            log.append([epoch,loss.item(),kl.item(),g[adj].mean().item(),g[neg].mean().item()])
    path = dest/f"gcn_{seed}"
    torch.save(dict(model=model.state_dict(),edges=edges,mu=mu,seed=seed),path.with_suffix(".pt"))
    np.savetxt(path.with_suffix(".tsv"),log,delimiter="\t",
               header="epoch\tloss\tkl\tpositive_cosine\tnegative_cosine",comments="")
    return mutual(g.numpy())


def graphs(seq,aa,rows,dest,inputs):
    begin = time.perf_counter()
    taxa = {"homo_sapiens":"9606","mus_musculus":"10090"}
    keys = [(taxa[r["species"]],r["symbol"]) for r in rows]
    ann = annotation(keys,mgi(inputs/"HOM_MouseHumanSequence.rpt"))
    yield "mgi",0,ann,time.perf_counter()-begin
    begin = time.perf_counter()
    x = features(seq)
    raw = mutual(x @ x.T)
    yield "k4",0,raw,time.perf_counter()-begin
    for seed in range(1447,1450):
        begin = time.perf_counter()
        groups = train(x,seed,dest)
        yield "vgae",seed,groups,time.perf_counter()-begin


if __name__=="__main__":
    main(graphs)
