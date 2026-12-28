"""Small, fixed-budget paired experiment. The test trace is diagnostic only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch
from torch import nn

from controls import macro_f1

N, WIDTH, EPOCHS = 256, 64, 30
HEADS = ("mask", "base")
ROLES = ("train", "val", "test", "external")


def make_panel(seed):
    dna, edits, sites, batch, init = np.random.SeedSequence(seed).spawn(5)
    parents = np.random.default_rng(dna).integers(0, 4, (4*N, WIDTH))
    mask = np.random.default_rng(sites).integers(0, 2, parents.shape)
    rng = np.random.default_rng(edits)
    mutant = (parents + (rng.random(parents.shape) < .1) *
              rng.integers(1, 4, parents.shape)) % 4
    # Condition on at least one substitution, excluding the exact-copy control.
    empty = np.flatnonzero((mutant == parents).all(axis=1))
    while len(empty):
        shape = (len(empty), WIDTH)
        mutant[empty] = (parents[empty] + (rng.random(shape) < .1) *
                         rng.integers(1, 4, shape)) % 4
        empty = empty[(mutant[empty] == parents[empty]).all(axis=1)]
    shuffle = np.random.default_rng(batch)
    orders = np.stack([shuffle.permutation(2*N) for _ in range(EPOCHS)])
    return parents, mutant, mask, orders, int(init.generate_state(1)[0])


def partition(panel, exposed):
    parents, mutant, mask, _, _ = panel
    offset = 0 if exposed else N
    ids = {"train": np.r_[2*N:3*N, offset:offset+N], "val": np.arange(N//2),
           "test": np.arange(N//2, N), "external": np.arange(3*N, 4*N)}
    out, seen = {}, set()
    for role, indices in ids.items():
        bases = (parents if role == "train" else mutant)[indices]
        overlap = set(indices).intersection(ids["train"])
        expected = exposed and role in ("val", "test")
        if role != "train" and len(overlap) != (len(indices) if expected else 0):
            raise ValueError(f"Incorrect exposure for {role}")
        for seq in bases:
            key = min(seq.tobytes(), (3-seq[::-1]).tobytes())
            if key in seen:
                raise ValueError("Exact or reverse-complement duplicate")
            seen.add(key)
        x = nn.functional.one_hot(torch.from_numpy(bases).long(), 4).float()
        y = torch.from_numpy(np.stack((mask[indices], bases == 0), axis=1)).long()
        out[role] = (x, y, indices)
    return out


class Probe(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.local = arch == "local_cnn"
        if self.local:
            self.encoder = nn.Sequential(nn.Conv1d(4, 48, 7, padding=3), nn.ReLU(),
                                         nn.Conv1d(48, 48, 7, padding=3), nn.ReLU(),
                                         nn.Conv1d(48, 48, 7, padding=3), nn.ReLU())
            self.head = nn.Conv1d(48, 4, 1)
        elif arch == "mlp":
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(4*WIDTH, 512), nn.ReLU(),
                                         nn.Linear(512, 512), nn.ReLU())
            self.head = nn.Linear(512, 4*WIDTH)
        else:
            raise ValueError(arch)

    def forward(self, x):
        h = self.encoder(x.transpose(1, 2) if self.local else x)
        return self.head(h).reshape(len(x), 2, 2, WIDTH)


def fit(data, arch, objective, orders, initial, dest):
    torch.manual_seed(initial)
    model = Probe(arch)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    x, y, _ = data["train"]
    active = [j for j, h in enumerate(HEADS) if objective in (h, "joint")]
    dest.mkdir()
    history = []
    for epoch, order in enumerate(orders, 1):
        model.train()
        total = 0.
        for idx in order.reshape(-1, 32):
            opt.zero_grad(set_to_none=True)
            logits = model(x[idx])
            loss = sum(nn.functional.cross_entropy(logits[:, j], y[idx, j]) for j in active)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        epoch_scores = {}
        with torch.no_grad():
            for role, (features, targets, ids) in data.items():
                pred = model(features).argmax(2).numpy()
                for j in active:
                    score = macro_f1(targets[:, j].numpy(), pred[:, j], 2)
                    epoch_scores[role + "_" + HEADS[j]] = score
                if epoch == len(orders):
                    np.savez_compressed(dest / f"{role}.npz", family=ids, y=targets[:, active].numpy(),
                                        prediction=pred[:, active], heads=np.array(HEADS)[active])
        history.append(dict(epoch=epoch, loss=total/len(x), **epoch_scores))
    torch.save(model.state_dict(), dest / "final.pt")
    (dest / "epochs.json").write_text(json.dumps(history, indent=2) + "\n")
    for j in active:
        yield dict(head=HEADS[j], **{r: epoch_scores[r+"_"+HEADS[j]] for r in ROLES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(201, 206)))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seed")
    for seed in args.seeds:
        panel = make_panel(seed)
        for exposure in (False, True):
            partition(panel, exposure)
    args.out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).parent
    meta = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                seeds=args.seeds, epochs=EPOCHS, n=N, width=WIDTH, threads=2,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, text=True).strip(),
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (Path(__file__), here / "controls.py")})
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (args.out / "metrics.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["seed", "exposure", "arch", "objective", "head", *ROLES],
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for seed in args.seeds:
            panel = make_panel(seed)
            np.savez_compressed(args.out / f"panel_{seed}.npz", parents=panel[0], mutants=panel[1],
                                masks=panel[2], orders=panel[3], init=panel[4])
            for exposure in ("absent", "present"):
                data = partition(panel, exposure == "present")
                for arch in ("mlp", "local_cnn"):
                    for objective in (*HEADS, "joint"):
                        name = f"{seed}_{exposure}_{arch}_{objective}"
                        for row in fit(data, arch, objective, *panel[3:], args.out / name):
                            writer.writerow(dict(seed=seed, exposure=exposure, arch=arch,
                                                 objective=objective, **row))
                        handle.flush()
                        print(name, "complete", flush=True)


if __name__ == "__main__":
    main()
