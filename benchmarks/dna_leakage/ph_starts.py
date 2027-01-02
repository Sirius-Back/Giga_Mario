"""Cross frozen PH starts with independent readout starts, fixing minibatch order."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from cad_transfer import initializer, pool, preflight
from intervention import verified
from nt_transfer import ASSAYS, TISSUES, BATCH, EPOCHS, HEAD, INITIAL, checksum, fit
from profile_panel import sha
from quantitative_grid import locked, plan
from refit_ledger import require
from zsv import save

PILOT="e8cd73b4604ad5fba8c12300764a4d79c3405183ddadf022bc47f6b97c49c7bc"
ORDER="7ca1ded44f94eb5019a0be8242e12e86da6334c0a448ebf86d5c202735a88ee6"
HEADS=(HEAD,171201,171202)
RANDOM=(INITIAL,171210,171211)
PRIMARY={"mouse":"atac","human":"ctcf"}
ARMS=("hf_w7_t25","family")


def grid(source):
    for enc,head,arm,mode in product((None,*RANDOM),HEADS,ARMS,(PRIMARY[source],"shared")):
        origin="pretrained" if enc is None else "random"
        previous=head==HEAD and enc in (None,INITIAL)
        name=(f"{origin}_{arm}_{mode}_0" if previous else
              f"{origin}_{enc if enc is not None else 'fixed'}_{head}_{arm}_{mode}")
        yield enc,head,arm,mode,origin,previous,name


def verify_model(m,tag,enc,head,weights):
    require(m["start_encoder"]==m["final_encoder"]==weights and
            m["order_sha256"]==ORDER and m["updates"]==440 and
            m["backbone_parameters"]==0 and m["supervised_parameters"]==66696,
            "Frozen weights, schedule or budget changed")
    if "experiment" in m:
        require(m["experiment"]==1712 and m["encoder_start"]==enc and
                m["head_start"]==head and m["assignment"]==tag["assignment"],
                "Unexpected start or assignment")


def run(root,mapping,baseline,checks,pilot,source,out):
    import torch
    from cad_trainable import Encoder, cuda_scan, strand_tokens
    from caduceus_cpu import ph_components
    spec=preflight(checks)
    audit,_=verified(pilot/"audit")
    old=pilot/("transfer_"+source)
    orig,_=verified(old)
    require(audit["scores_sha256"]==PILOT and audit["inputs"][source]==orig["scores_sha256"]
            and orig["encoder"]==spec,"Wrong pilot")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    fresh=initializer(spec,root,checks)
    cohort=locked(root,mapping,baseline/"heads_nt_random")
    rows=cohort[0]
    y=np.array([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in rows],float)
    plans={t["method"]:(t,q) for t,q in plan(cohort,0) if t["source"]==source and t["method"] in ARMS}
    require(len(plans)==2 and not (out/"manifest.json").exists(),"Incomplete plan or run already finished")
    out.mkdir(exist_ok=True)
    records,heads,weights,archives=[],{},{},{}
    for enc,head,arm,mode,origin,reuse,name in grid(source):
        if enc not in weights:
            if enc in (None,INITIAL):
                net,x,_=fresh(root,baseline,rows,origin)
            else:
                torch.manual_seed(enc)
                net=Encoder(ph_components(root/"input/cad",True),cuda_scan())
                path=out/f"initial_{enc}.pt"
                if not path.exists():
                    torch.save(net.state_dict(),path)
                net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
                archives[str(enc)]=sha(path)
                np.testing.assert_array_equal(x,strand_tokens([r["dna"] for r in rows]))
            weights[enc]=checksum(net)
            require(len(set(weights.values()))==len(weights),"Repeated encoder weights")
        tag,q=plans[arm]
        require(tag["seed"]==HEAD and tag["unique_train"]==len(q["train"])==550,"Changed allocation")
        path=(old if reuse else out)/name
        if not path.exists():
            require(not reuse,"Missing pilot model")
            detail=dict(tag,seed=head,origin=origin,tune=0)
            metrics,info=fit(net,x,y,q,mode,False,"cuda",detail,path,pool=pool,
                             order_seed=HEAD,encoder_seed=INITIAL if enc is None else enc)
            files={p.name:sha(p) for p in path.iterdir()}
            save(path,metrics,**info,files=files,experiment=1712,encoder_start=enc,head_start=head,
                 assignment=tag["assignment"],updates=440,gpu=spec["gpu"],torch=spec["torch"])
        m,scores=verified(path)
        require(reuse==("experiment" not in m) and m["gpu"]==spec["gpu"] and m["torch"]==spec["torch"],
                "Inconsistent device or provenance")
        verify_model(m,tag,enc,head,weights[enc])
        require(all(sha(path/k)==m["files"][k] for k in ("predictions.npz","history.tsv","states.pt","tissues.tsv")),
                "Changed forecast or state")
        require(heads.setdefault(head,m["start_head"])==m["start_head"],"Changed initial readout")
        relevant=[r for r in scores if r["assay"]==PRIMARY[source]]
        require(len(relevant)==2 and {r["stage"] for r in relevant}=={"selected","last"}
                and all(r["assignment"]==tag["assignment"] and r["origin"]==origin and
                        r["mode"]==mode and int(r["seed"])==head and r["tune"]=="0" for r in relevant),
                "Wrong comparison")
        records.append(dict(source=source,mode=mode,method=arm,encoder=enc if enc is not None else "pretrained",
                            head=head,reused=int(reuse),folder=name,encoder_sha=weights[enc],head_sha=heads[head],
                            scores=m["scores_sha256"],history=m["files"]["history.tsv"],
                            predictions=m["files"]["predictions.npz"],tissues=m["files"]["tissues.tsv"]))
    require(len(records)==48 and len(set(heads.values()))==3 and len(weights)==4,"Incomplete factorial")
    save(out,records,source=source,pilot=PILOT,order=ORDER,archives=archives,encoder=spec,
         epochs=EPOCHS,batch=BATCH,note="Frozen PH. Eight reused, forty new. Single allocation.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","baseline","checks","pilot","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--source",choices=PRIMARY,required=True)
    run(**vars(p.parse_args()))
