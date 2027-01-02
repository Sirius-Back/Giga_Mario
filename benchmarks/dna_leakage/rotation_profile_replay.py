"""Check one slot of profile fits and export labelled learning curves for every tissue."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from fixed_cpu_audit import files
from fixed_draw_audit import validated
from fixed_queries import ORDER
from intervention import verified
from profile_panel import CHANNELS
from quantitative_contrasts import counts
from quantitative_fit import BP, EPOCHS, select
from quantitative_replay import ENDPOINTS, replay, selection
from refit_ledger import require
from rotation_profiles import JOBS, PREFLIGHT, configs, parser, prepare, protocol, verify_preflight
from zsv import save

FIT_COMMIT="f3759a43d95157b8a84deb30f8a9dc7e808069f8"


def digest(data):
    """Compare forecasts in sorted global row order despite cyclic target role names."""
    h=hashlib.sha256()
    for k in sorted(set(data)-{"val","test","zsv"}):
        v=data[k]
        h.update(repr((k,v.dtype.str,v.shape)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def curves(folder,tag,q,seq,targets):
    import torch
    mode=tag["mode"]
    state=torch.load(folder/"states.pt",map_location="cpu",weights_only=True)
    require(state["initial_seed"]==tag["start"],"Initialization mismatch")
    records=replay(folder,seq,targets,q,mode,tag["arch"],ORDER)
    require(len(records)==4*len(select(mode)) and all(r["available"] for r in records),
            "Incomplete selected or final replay")
    with (folder/"history.tsv").open() as f:
        index,picks=selection(list(csv.DictReader(f,delimiter="\t")),select(mode),EPOCHS)
    with np.load(folder/"predictions.npz",allow_pickle=False) as arrays:
        forecast=digest(arrays)
    for col in select(mode):
        c=CHANNELS[col]
        for endpoint in ENDPOINTS:
            denom=counts(targets[2],q,c,endpoint)
            picked=picks[c+"_"+endpoint]
            for epoch in range(1,EPOCHS+1):
                values=validated(index,c,endpoint,epoch,denom)
                # The older pass_skill diagnostic includes the internal holdout.
                # Preserve it for comparison, never as an eligibility criterion.
                learned=all(values[k+"_pass"] for k in ("train","source_val","val","test"))
                yield dict(**tag,channel=c,endpoint=endpoint,picked=picked,learned=int(learned),
                           forecast=forecast,**values)


def run(slot,preflight,base,out,**paths):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rows,cells,targets=prepare(**paths)
    verify_preflight(*verified(preflight),cells,targets[2])
    jobs=list(configs(cells,slot))
    folder=base/str(slot)
    meta,training=verified(folder)
    spec=dict(slot=slot,commit=FIT_COMMIT,preflight=PREFLIGHT,torch=str(torch.__version__),
              bpnet=BP if JOBS[slot][0]=="bpnet_lite" else None,**protocol())
    require(all(meta[k]==v for k,v in spec.items()) and len(training)==12,"Unregistered fit ledger")
    seq=[r["dna"] for r in rows]
    results=[]
    for (tag,q),record in zip(jobs,training):
        require(all(record[k]==str(v) for k,v in tag.items()),"Different model assignment")
        path=folder/tag["folder"]
        files(path,record)
        print(slot,tag["folder"],flush=True)
        results.extend(curves(path,tag,q,seq,targets))
    require(len(results)==2560,"Incomplete per-epoch analysis")
    out.mkdir()
    save(out,results,slot=slot,training=meta["scores_sha256"],fit_commit=FIT_COMMIT,
         preflight=PREFLIGHT,**protocol())


if __name__=="__main__":
    p=parser()
    p.add_argument("--preflight",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--slot",type=int,required=True)
    run(**vars(p.parse_args()))
