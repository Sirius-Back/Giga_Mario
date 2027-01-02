"""Recover per-tissue PH diagnostics for every epoch of the frozen factorial."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cad_transfer import initializer, pool, preflight
from intervention import verified
from nt_transfer import ASSAYS, TISSUES, BATCH, EPOCHS, HEAD, INITIAL, checksum, fit, select
from ph_starts import ARMS, ORDER, PILOT, PRIMARY, grid, verify_model
from profile_panel import sha
from quantitative_fit import membership
from quantitative_grid import locked, plan
from reciprocal_outputs import per_output
from refit_ledger import require
from zsv import save

STARTS = "8bceb386d82a98d56fba6f3366527b577f732c4c"


def memoize(net, compute):
    """Reuse only identical ordered batches from this exact frozen encoder."""
    cache = {}

    def fetch(model, batch):
        require(model is net and not net.training and not any(p.requires_grad for p in net.parameters()),
                "Cache requires a single frozen encoder")
        x = batch.detach().cpu().contiguous().numpy()
        key = (x.dtype.str, x.shape, x.tobytes())
        if key not in cache:
            cache[key] = compute(net, batch).detach()
        return cache[key]
    return fetch


def check_replay(original, replay, ledger):
    for file, field in (("history.tsv", "history"), ("tissues.tsv", "tissues")):
        require(sha(original/file) == sha(replay/file) == ledger[field], "Changed metric trajectory")
    require(sha(original/"predictions.npz") == ledger["predictions"], "Changed original forecasts")
    with np.load(original/"predictions.npz", allow_pickle=False) as a, \
         np.load(replay/"predictions.npz", allow_pickle=False) as b:
        require(set(a.files) == set(b.files), "Changed prediction keys")
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


def by_tissue(folder, captured, tag, assay, mode, y, q):
    ids, local = membership(q, len(y))
    cols = [select(mode).index(i) for i in select(assay)]
    obs = y[ids][:, select(assay)]
    with (folder/"history.tsv").open() as f:
        curve = [r for r in csv.DictReader(f, delimiter="\t") if r["assay"] == assay]
    require(len(captured) == EPOCHS and [int(r["epoch"]) for r in curve] == list(range(1, EPOCHS+1)),
            "Incomplete frozen trajectory")
    for record, values in zip(curve, captured):
        pred = values[:, cols]
        ref = dict(tag, mode=mode, **record)
        for j, t in enumerate(per_output(ref, obs, pred, local)):
            require(t["tissue"] == TISSUES[j], "Tissue order changed")
            for role in ("val", "test"):
                z = local[role]
                t[role+"_constant"] = np.mean((obs[z, j]-pred[z, j].mean())**2)
            yield t


def run(root, mapping, baseline, checks, pilot, starts, source, out):
    import torch
    from cad_trainable import Encoder, cuda_scan
    from caduceus_cpu import ph_components
    spec = preflight(checks)
    meta, records = verified(starts)
    require(meta["commit"] == STARTS and meta["order"] == ORDER and meta["source"] == source
            and meta["pilot"] == PILOT and meta["encoder"] == spec and len(records) == 48,
            "Unverified factorial")
    require(not out.exists(), "Use a fresh output directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fresh = initializer(spec, root, checks)
    cohort = locked(root, mapping, baseline/"heads_nt_random")
    rows = cohort[0]
    y = np.array([[int(r[a+"_"+t]) for a in ASSAYS for t in TISSUES] for r in rows], float)
    plans = {t["method"]: (t, q) for t, q in plan(cohort, 0)
             if t["source"] == source and t["method"] in ARMS}
    previous = pilot/("transfer_"+source)
    active = "unset"
    results = []
    assay = PRIMARY[source]
    for config, ledger in zip(grid(source), records):
        enc, head, arm, mode, origin, reuse, name = config
        require(ledger["folder"] == name and int(ledger["reused"]) == reuse, "Changed fit order")
        folder = (previous if reuse else starts)/name
        m, _ = verified(folder)
        require(m["scores_sha256"] == ledger["scores"] and ledger["head_sha"] == m["start_head"],
                "Wrong model receipt")
        if enc != active:
            if enc in (None, INITIAL):
                net, x, _ = fresh(root, baseline, rows, origin)
            else:
                path = starts/f"initial_{enc}.pt"
                require(sha(path) == meta["archives"][str(enc)], "Random encoder archive changed")
                net = Encoder(ph_components(root/"input/cad", True), cuda_scan())
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            active, frozen = enc, memoize(net, pool)
        tag, q = plans[arm]
        verify_model(m, tag, enc, head, checksum(net))
        require(ledger["encoder_sha"] == m["start_encoder"], "Encoder mismatch")
        detail = dict(tag, seed=head, origin=origin, tune=0)
        captured = []
        print(name, flush=True)
        with TemporaryDirectory() as tmp:
            replay = Path(tmp)/"repeat"
            _, info = fit(net, x, y, q, mode, False, "cuda", detail, replay, pool=frozen,
                          order_seed=HEAD, encoder_seed=INITIAL if enc is None else enc,
                          epoch_predictions=captured)
            require(all(info[k] == m[k] for k in info), "Readout or schedule mismatch")
            check_replay(folder, replay, ledger)
        for t in by_tissue(folder, captured, detail, assay, mode, y, q):
            results.append(dict(t, encoder=ledger["encoder"], head=head, folder=name))
    require(len(results) == 48*EPOCHS*4, "Missing tissue readouts")
    out.mkdir()
    save(out, results, source=source, starts=meta["scores_sha256"], epochs=EPOCHS,
         batch=BATCH, order=ORDER, note="Exact replay of #1712. No additional replicates.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "mapping", "baseline", "checks", "pilot", "starts", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--source", choices=PRIMARY, required=True)
    run(**vars(p.parse_args()))
