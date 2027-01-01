"""Frozen PH on the ten training-only resamples, with the same queries as #1712."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from cad_transfer import initializer, pool, preflight
from fixed_cpu_audit import PREFLIGHT
from fixed_queries import assignments
from intervention import verified
from nt_transfer import ASSAYS, TISSUES, BATCH, EPOCHS, HEAD, checksum, fit
from ph_starts import ARMS, HEADS, ORDER, PRIMARY, verify_model
from ph_tissue_replay import by_tissue, memoize
from profile_panel import sha
from quantitative_grid import locked
from refit_ledger import require
from zsv import save

REFERENCE = {
    "human": "ec6fc6e4f686649df95086d3f377156deaa2ec39c3edfb27524c9296d4744fcb",
    "mouse": "3e52de3ae4164c7d69b95d9529bb89d296cebbe8ea62e65131f1a739b1036444",
}


def grid(source):
    return product(range(1,11), ARMS, HEADS[:2], (PRIMARY[source], "shared"))


def metadata(tag, head):
    # The assignment ledger also contains query hashes named after the loss columns.
    fields = ("source", "method", "assignment", "draw", "unique_train")
    return dict({k:tag[k] for k in fields}, seed=head, order=HEAD, origin="pretrained", tune=0)


def reference_heads(records, source, encoder):
    selected = [r for r in records if r["encoder"]=="pretrained" and int(r["head"]) in HEADS[:2]]
    expected = {(a,h,m) for _,a,h,m in grid(source)}
    require(len(selected)==8 and {(r["method"],int(r["head"]),r["mode"]) for r in selected}==expected,
            "Incomplete reference")
    heads = {}
    for r in selected:
        h = int(r["head"])
        require(r["source"]==source and r["encoder_sha"]==encoder and
                heads.setdefault(h,r["head_sha"])==r["head_sha"], "Reference mismatch")
    require(len(set(heads.values()))==2, "Repeated initialization")
    return heads


def run(root, mapping, baseline, checks, fixed, starts, source, out):
    import torch
    spec = preflight(checks)
    meta, records = verified(starts)
    frozen_plan, ledger = verified(fixed)
    require(meta["scores_sha256"]==REFERENCE[source] and meta["encoder"]==spec and
            meta["order"]==ORDER and not out.exists(), "Changed device, starts or existing output")
    cohort = locked(root, mapping, baseline/"heads_nt_random")
    entries = list(assignments(cohort))
    require(frozen_plan["scores_sha256"]==PREFLIGHT and frozen_plan["reference"]==cohort[-1]
            and ledger==[{k:str(v) for k,v in t.items()} for t,_ in entries], "Changed allocations")
    plans = {(t["draw"],t["method"]):(t,q) for t,q in entries if t["source"]==source}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = cohort[0]
    y = np.array([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in rows], float)
    net, x, _ = initializer(spec, root, checks)(root, baseline, rows, "pretrained")
    encoder = checksum(net)
    heads = reference_heads(records, source, encoder)
    frozen = memoize(net, pool)
    out.mkdir()
    results, receipts = [], {}
    for draw, arm, head, mode in grid(source):
        tag, q = plans[draw,arm]
        detail = metadata(tag, head)
        name = f"{draw}_{arm}_{head}_{mode}"
        folder = out/name
        captured = []
        print(name, flush=True)
        metrics, info = fit(net, x, y, q, mode, False, "cuda", detail, folder, pool=frozen,
                            order_seed=HEAD, epoch_predictions=captured)
        updates = EPOCHS*((len(q["train"])+BATCH-1)//BATCH)
        verify_model(dict(info, updates=updates), tag, None, head, encoder)
        require(info["start_head"]==heads[head] and len(q["train"])==550, "Readout or size drift")
        files = {f.name:sha(f) for f in folder.iterdir()}
        save(folder, metrics, **info, updates=updates, files=files, assignment=tag["assignment"])
        receipts[name] = sha(folder/"manifest.json")
        for t in by_tissue(folder, captured, detail, PRIMARY[source], mode, y, q):
            results.append(dict(t, head=head, folder=name, assignment=tag["assignment"]))
    require(len(results)==80*EPOCHS*4 and len(receipts)==80, "Missing training draw")
    save(out, results, source=source, starts=REFERENCE[source], preflight=PREFLIGHT, order=ORDER,
         encoder=spec, epochs=EPOCHS, batch=BATCH, receipts=receipts,
         note="Historical queries. Training-only resampling. Do not select by external performance.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","mapping","baseline","checks","fixed","starts","out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--source", choices=PRIMARY, required=True)
    run(**vars(p.parse_args()))
