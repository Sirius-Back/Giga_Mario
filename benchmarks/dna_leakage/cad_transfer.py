"""Run a guarded Caduceus-PH pilot in the same supervised loop as NT-v2."""
import argparse
import hashlib
from pathlib import Path

from intervention import verified
from nt_transfer import BATCH, EPOCHS, HEAD, INITIAL, ORIGINS, checksum, run as train
from nt_transfer_audit import run as audit
from refit_ledger import linked, require

GUARD="b40a262699b06f307d92de6a58da8163cceed870"
SOURCES={"cad_trainable.py":"e5071fe1d6bcf307ae97a744be09bdab09d601d296d93d7b9d4c0df4ada890c1",
         "caduceus_cpu.py":"24570b8071ab725fcca5b67b4d8c0037f205000bf8e80f7569c9907cbf5422d9"}


def equal_width(embeddings):
    """Match mean square over the 512 inputs before the shared, non-affine LayerNorm."""
    from torch.nn import functional as F
    if embeddings.ndim!=2 or embeddings.shape[1]!=256:
        raise ValueError("Expected 256 pooled PH features")
    centered=embeddings-embeddings.mean(-1,keepdim=True)
    return F.pad(centered*2**.5,(0,256))


def pool(net,ids):
    from cad_trainable import pooled
    return equal_width(pooled(net,ids))


def check_probes(cpu,gpu,weights,extension,archive):
    spec=dict(family="Caduceus-PH",weights=weights,extension=extension,features=256,random_file=archive,
              projection="center, scale by sqrt(2), then append 256 zeros")
    fixed={}
    for (m,rows),device,scan,batch in ((cpu,"cpu","recurrence",2),(gpu,"cuda",extension,BATCH)):
        expected=dict(commit=GUARD,seed=INITIAL,short=23,full_batch=batch,weights=weights,
                      device=device,scan=scan,random_file=archive)
        require(all(m[k]==v for k,v in expected.items()) and len(rows)==len(ORIGINS)
                and {r["origin"] for r in rows}==set(ORIGINS),"Missing PH preflight")
        spec[device]=m["scores_sha256"]
        for r in rows:
            origin=r["origin"]
            require(fixed.setdefault(origin,r["start_encoder"])==r["start_encoder"] and
                    int(r["parameters"])==7725312 and int(r["grad_tensors"])==274 and
                    0<=float(r["grad_relative"])<=.002,"Inconsistent PH starts or gradients")
            if device=="cuda":
                require(int(r["peak_bytes"])>0 and r["updated"]!=r["start_encoder"] and
                        0<=float(r["repeat_relative"])<=.002,"No valid device update")
                spec.update(gpu=m["gpu"],torch=m["torch"])
    require(len(set(fixed.values()))==2,"Repeated encoder starts")
    return dict(spec,starts=fixed)


def preflight(folder):
    from cad_trainable import EXTENSION, RANDOM_FILE, WEIGHTS
    for name,digest in SOURCES.items():
        code=Path(__file__).with_name(name).read_bytes().replace(b"\r\n",b"\n")
        require(hashlib.sha256(code).hexdigest()==digest,"Encoder implementation changed")
    return check_probes(verified(folder/"cpu_fixed"),verified(folder/"gpu_fixed"),WEIGHTS,EXTENSION,RANDOM_FILE)


def initializer(spec,root,checks):
    import torch
    from cad_trainable import cached, cuda_scan, model, pooled, strand_tokens
    from frozen_tissue import load
    require(torch.cuda.is_available() and torch.cuda.get_device_name()==spec["gpu"] and
            torch.__version__==spec["torch"],"Device differs from the PH smoke test")
    scan=cuda_scan()
    _,groups=load(root)
    idx=groups["mouse"]["source_val"][:BATCH]
    inputs=None
    errors={}

    def fresh(folder,baseline,rows,origin):
        nonlocal inputs
        require(folder==root and origin in ORIGINS,"Wrong initialization request")
        random=origin=="random"
        net=model(root,random,scan,checks/"initial/random.safetensors").eval()
        require(checksum(net)==spec["starts"][origin],"Fresh encoder differs from the numerical reference")
        if inputs is None:
            inputs=strand_tokens([r["dna"] for r in rows])
        if origin not in errors:
            ref=torch.as_tensor(cached(root,random,idx)).float()
            with torch.no_grad():
                observed=pooled(net.cuda(),torch.as_tensor(inputs[idx],device="cuda")).cpu()
            torch.testing.assert_close(observed,ref,rtol=5e-4,atol=5e-4)
            errors[origin]=float((observed-ref).abs().max())
        return net,inputs,errors[origin]
    return fresh


def audit_receipts(folder,spec):
    for sp in ("human","mouse"):
        path=folder/("transfer_"+sp)
        top,rows=verified(path)
        require(top["encoder"]==spec and top["gpu"]==spec["gpu"] and top["batch"]==BATCH
                and top["epochs"]==EPOCHS and top["head_seed"]==HEAD and top["slot"]==0,
                "Invalid PH allocation")
        fits={(r["origin"],r["method"],r["mode"],r["tune"]) for r in rows}
        require(len(fits)==24,"Missing PH fits")
        for k in fits:
            m,_=verified(path/"_".join(k))
            require(m["start_encoder"]==spec["starts"][k[0]] and m["torch"]==spec["torch"]
                    and m["backbone_parameters"]==7725312*int(k[-1]) and m["supervised_parameters"]==66696,
                    "Unverified parameter budget")


def geometry(folder):
    m,rows=verified(folder)
    require(len(rows)==160 and m.get("slot",0)==0 and m["batch"]==BATCH and m["epochs"]==EPOCHS,
            "Incomplete matched pilot")
    inputs=linked(folder/"macro.tsv",m["files"]["macro.tsv"],128)
    inputs+=linked(folder/"tissues.tsv",m["files"]["tissues.tsv"],512)
    resources=linked(folder/"resources.tsv",m["files"]["resources.tsv"],48)
    require(all(int(r["updates"])==440 and int(r["supervised_parameters"])==66696 for r in resources),
            "Different batch or head budget")
    fields=("source","method","origin","mode","tune","assay","stage","tissue","order","seed",
            "assignment","train_n","unique_train","val_kin","test_kin","zsv_kin")
    keys={tuple(r[k] for k in fields) for r in inputs}
    require(len(keys)==640,"Repeated evaluation")
    return m,keys


def compare_geometry(nt,ph,spec):
    from frozen_tissue import NT
    a,old=geometry(nt)
    b,new=geometry(ph)
    require(a["encoder"]==NT and b["encoder"]==spec and old==new and a["graph"]==b["graph"]
            and a["assignment_source"]==b["assignment_source"]
            and a["starts"]["head"]==b["starts"]["head"],"Unpaired NT and PH pilots")


def run(root,mapping,baseline,checks,pilot,source=None,nt_audit=None):
    spec=preflight(checks)
    if source is not None:
        train(root,mapping,baseline,source,pilot/("transfer_"+source),encoder_spec=spec,
              initialize=initializer(spec,root,checks),pool=pool)
    else:
        if nt_audit is None:
            raise ValueError("Missing NT audit for role comparison")
        audit_receipts(pilot,spec)
        if not (pilot/"audit").exists():
            audit(root,mapping,baseline,pilot,pilot/"audit",encoder_spec=spec)
        compare_geometry(nt_audit,pilot/"audit",spec)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","baseline","checks","pilot"):
        p.add_argument("--"+name,type=Path,required=True)
    commands=p.add_mutually_exclusive_group(required=True)
    commands.add_argument("--source",choices=("mouse","human"))
    commands.add_argument("--nt-audit",type=Path)
    run(**vars(p.parse_args()))
