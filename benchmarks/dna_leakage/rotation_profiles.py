"""Fresh quantitative fits for one historical rotation, source and architecture."""
from itertools import product
from pathlib import Path

import numpy as np

from fixed_queries import ARMS, INITIAL, ORDER
from intervention import verified
from profile_panel import sha
from quantitative_fit import BP, EPOCHS, MODES, fit, membership, select
from quantitative_grid import SOURCES
from quantitative_replay import FILES, selection
from refit_ledger import require
from rotation_panel import describe, parser, prepare, protocol
from zsv import save

PREFLIGHT="7126a244ad12641ae2fe001c9b744c68ad6dd4083473b9f3efae219456749899"
JOBS=tuple(product(("gc_cpg","bpnet_lite"),range(3),SOURCES))


def verify_preflight(meta,records,cells,ends):
    require(meta["scores_sha256"]==PREFLIGHT and all(meta[k]==v for k,v in protocol().items()),
            "Unknown coverage receipt")
    require(records==[{k:str(v) for k,v in row.items()} for row in describe(cells,ends)],
            "Changed role or target coverage")


def configs(cells,slot):
    require(0<=slot<len(JOBS),"Unknown training slot")
    arch,turn,sp=JOBS[slot]
    selected=[(arm,q) for source,t,arm,q,_ in cells if source==sp and t==turn]
    require(len(selected)==2 and set(dict(selected))==set(ARMS),"Incomplete filter pair")
    for (arm,q),seed,mode in product(selected,INITIAL,MODES):
        name=f"{arm}_{seed}_{mode}"
        yield dict(arch=arch,source=sp,rotation=turn,method=arm,start=seed,mode=mode,folder=name),q


def run(slot,preflight,out,**paths):
    import torch
    rows,cells,targets=prepare(**paths)
    verify_preflight(*verified(preflight),cells,targets[2])
    jobs=list(configs(cells,slot))
    seq=[r["dna"] for r in rows]
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    results=[]
    out.mkdir()
    for tag,q in jobs:
        path=out/tag["folder"]
        arch,mode=tag["arch"],tag["mode"]
        print("start",slot,tag["folder"],flush=True)
        history,picks=fit(seq,targets,q,mode,arch,ORDER,path,initial_seed=tag["start"])
        _,expected=selection(history,select(mode),EPOCHS)
        state=torch.load(path/"states.pt",map_location="cpu",weights_only=True)
        require(state["chosen"]==expected==picks and len(picks)==2*len(select(mode))
                and state["initial_seed"]==tag["start"] and state["seed"]==ORDER
                and state["train_order"]==protocol()["train_order"],"Fit receipt mismatch")
        ids,local=membership(q,len(seq))
        with np.load(path/"predictions.npz",allow_pickle=False) as data:
            for k,v in dict(local,ids=ids).items():
                np.testing.assert_array_equal(data[k],v)
            require(set(data.files)=={"ids",*local}|{k+"_"+s for k in picks for s in ("selected","last")},
                    "Incomplete predictions")
        results.append(dict(**tag,**{k:sha(path/f) for k,f in FILES.items()}))
    require(len(results)==12,"Incomplete rotation fits")
    save(out,results,slot=slot,preflight=PREFLIGHT,bpnet=BP if arch=="bpnet_lite" else None,
         torch=str(torch.__version__),**protocol())


if __name__=="__main__":
    p=parser()
    p.add_argument("--preflight",type=Path,required=True)
    p.add_argument("--slot",type=int,required=True)
    run(**vars(p.parse_args()))
