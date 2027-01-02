"""Repeat only the changed stopping case from the cross-node pilot."""
import argparse
import csv
from pathlib import Path
import socket

from fixed_cpu_audit import ORIGINAL, files, load, compare
from fixed_queries import ORDER, assignments
from intervention import verified
from profile_panel import sha
from quantitative_fit import fit
from quantitative_grid import locked, panel
from zsv import save

REPEAT="573f19f18553d98828edbb4733e1953d097c5e87d9f4226c48b89e9bfd03cb1f"


def minima(rows,channel,endpoint):
    values=[(float(r["source_val"]),int(r["epoch"])) for r in rows
            if (r["channel"],r["endpoint"])==(channel,endpoint)]
    if sorted(epoch for _,epoch in values)!=list(range(1,21)):
        raise ValueError("Incomplete history")
    if any(not 0<=value<float("inf") for value,_ in values):
        raise ValueError("Invalid source loss")
    (x,i),(y,j)=sorted(values)[:2]
    return dict(best=i,runner_up=j,loss=x,margin=y-x)


def run(root,mapping,reference,targets,cells,repeat,out):
    import torch
    if out.exists():
        raise FileExistsError(out)
    ref=cells/"human_family_bpnet_lite"
    meta,old=verified(ref)
    m,rows=verified(repeat)
    if meta["scores_sha256"]!=ORIGINAL["human","family"] or m["scores_sha256"]!=REPEAT:
        raise ValueError("Unexpected comparison")
    orig=next(r for r in old if r["mode"]=="ctcf")
    previous,=[r for r in rows if r["folder"]=="human_family_15520_ctcf"]
    paths=[ref/"ctcf",repeat/previous["folder"],out/"fit"]
    for folder,r in zip(paths,(orig,previous)):
        files(folder,r)
    cohort=locked(root,mapping,reference)
    (tag,q),=[(t,q) for t,q in assignments(cohort) if (t["source"],t["method"],t["draw"])==("human","family",0)]
    y,digest=panel(targets)
    if (tag["assignment"]!=orig["assignment"] or tag["assignment"]!=previous["assignment"]
            or meta["targets"]!=digest or m["targets"]!=digest):
        raise ValueError("Different role assignment or targets")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    out.mkdir()
    fit([r["dna"] for r in cohort[0]],y,q,"ctcf","bpnet_lite",ORDER,paths[2],initial_seed=ORDER)
    loaded=[load(folder,"ctcf",start) for folder,start in zip(paths,(None,ORDER,ORDER))]
    checks=list(compare(loaded[1],loaded[2],tag["assignment"]))
    if len(checks)!=16:
        raise ValueError("Missing selected or final outputs")
    summaries=[]
    for label,folder in zip(("archived","cross_node","same_node"),paths):
        with (folder/"history.tsv").open() as f:
            history=list(csv.DictReader(f,delimiter="\t"))
        for channel,endpoint in sorted({(x["channel"],x["endpoint"]) for x in history}):
            info=minima(history,channel,endpoint)
            summaries.append(dict(run=label,channel=channel,endpoint=endpoint,**info))
    hashes={name:[sha(p/name) for p in paths] for name in ("history.tsv","predictions.npz","states.pt")}
    save(out,summaries,host=socket.gethostname(),assignment=tag["assignment"],targets=digest,
         torch=torch.__version__,threads=torch.get_num_threads(),hashes=hashes,
         identical_history=hashes["history.tsv"][1]==hashes["history.tsv"][2],
         identical_predictions=hashes["predictions.npz"][1]==hashes["predictions.npz"][2],
         prediction_max=max(r["prediction_max"] for r in checks),
         same_node_epoch_changes=sum(r["changed_epoch"] for r in checks),
         note="One preidentified fit. Earliest minimum of source selection loss. No additional biological replicate.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","targets","cells","repeat","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
