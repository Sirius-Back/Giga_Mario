"""Same-budget and train-fit-matched MLP probes. No validation-based selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from controls import macro_f1
from train_probe import HEADS, Probe, make_panel, partition
from zsv import integrity, metrics, save

LIMIT = 60
TARGET = .995


def preflight(data):
    seq, family, roles = {}, {}, {}
    for role, (x, _, ids) in data.items():
        for b, i in zip(x.argmax(-1).numpy(), ids):
            key = (role, int(i))
            seq[key] = "".join("ACGT"[j] for j in b)
            family[key] = int(i)
            roles[key] = "zsv" if role == "external" else role
    return integrity(seq, family, roles)


def reached(train, active):
    return min(train[j] for j in active) >= TARGET


def fit(data, seed, initial, objective, dest):
    torch.manual_seed(initial)
    model = Probe("mlp")
    active = {"mask":[0], "base":[1], "joint":[0,1]}[objective]
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(5)[3])
    dest.mkdir()
    x, y, _ = data["train"]
    trace, matched = [], False
    for epoch in range(1, LIMIT+1):
        model.train()
        for idx in rng.permutation(len(x)).reshape(-1,32):
            opt.zero_grad(set_to_none=True)
            out = model(x[idx])
            loss = sum(nn.functional.cross_entropy(out[:,j], y[idx,j]) for j in active)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = {role:model(a).argmax(2).numpy() for role,(a,_,_) in data.items()}
        scores = {role:{j:macro_f1(target[:,j].numpy(),pred[role][:,j],2) for j in active}
                  for role,(_,target,_) in data.items()}
        trace.append(dict(epoch=epoch, **scores))
        picks = []
        if not matched and reached(scores["train"], active):
            picks.append("matched")
            matched = True
        if epoch in (30,LIMIT):
            picks.append(f"epoch{epoch}")
        for tag in picks:
            torch.save(model.state_dict(), dest/f"{tag}.pt")
            np.savez_compressed(dest/f"{tag}.npz", **{r:p[:,active] for r,p in pred.items()})
            # Read back the serialized checkpoint independently of the optimizer state.
            check = Probe("mlp")
            check.load_state_dict(torch.load(dest/f"{tag}.pt", weights_only=True))
            check.eval()
            with torch.no_grad():
                for r, (xx,_,_) in data.items():
                    np.testing.assert_array_equal(check(xx).argmax(2).numpy(), pred[r])
            for j in active:
                yield dict(head=HEADS[j], endpoint=tag, epoch=epoch,
                           **metrics(*(scores[r][j] for r in ("train","val","test","external"))))
    (dest/"epochs.json").write_text(json.dumps(trace)+"\n")
    if not matched:
        (dest/"unmatched.txt").write_text("Train threshold not reached\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    panels = {seed:make_panel(seed) for seed in range(301,311)}
    for panel in panels.values():
        for exposed in (False, True):
            preflight(partition(panel, exposed))
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed, panel in panels.items():
        np.savez_compressed(args.out/f"{seed}.npz", parent=panel[0], mutant=panel[1], mask=panel[2])
        for exposed in (False, True):
            data = partition(panel, exposed)
            exposure = "present" if exposed else "absent"
            stats = preflight(data)
            for objective in ("mask","base","joint"):
                dest = args.out/f"{seed}_{exposure}_{objective}"
                for result in fit(data, seed, panel[4], objective, dest):
                    rows.append(dict(seed=seed, exposure=exposure, objective=objective, **stats, **result))
                print(dest.name, "matched" if (dest/"matched.pt").exists() else "unmatched", flush=True)
    save(args.out, rows, torch=torch.__version__, target=TARGET, limit=LIMIT)


if __name__ == "__main__":
    main()
