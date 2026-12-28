"""Re-evaluate saved and group-preserving validation on the paired 50k panel."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch
from torch import nn

from audit import audit, carve, read_assignments, read_holdout, read_panel, ROLES
from controls import macro_f1


def nearest(x, train, query):
    # A one-hot dot product is an exact count of matching positions.
    ref = x[train].T.contiguous()
    return torch.cat([train[(x[idx] @ ref).argmax(1)] for idx in query.split(256)])


def run(x, y, indices, dest, stream):
    train = indices["train"]
    results = {"nearest": {}, "epochs": []}
    for r, idx in indices.items():
        if r != "train":
            nn_ids = nearest(x, train, idx)
            np.save(dest / f"{r}_neighbor.npy", nn_ids.numpy())
            results["nearest"][r] = macro_f1(y[idx].numpy(), y[nn_ids].numpy(), 2)
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(400, 1024), nn.ReLU(), nn.Linear(1024, 1024),
                          nn.ReLU(), nn.Linear(1024, 200), nn.Unflatten(1, (100, 2)))
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(stream)
    for epoch in range(1, 21):
        model.train()
        total = 0.
        for batch in train[rng.permutation(len(train))].split(64):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[batch]).transpose(1, 2), y[batch])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.item()*len(batch)
        scores = dict(epoch=epoch, loss=total/len(train))
        model.eval()
        with torch.no_grad():
            for r, idx in indices.items():
                pred = torch.cat([model(x[q]).argmax(-1) for q in idx.split(512)])
                scores[r] = macro_f1(y[idx].numpy(), pred.numpy(), 2)
                if epoch == 20:
                    np.savez_compressed(dest / f"{r}.npz", index=idx.numpy(),
                                        truth=y[idx].numpy(), pred=pred.numpy())
        results["epochs"].append(scores)
        (dest / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        print(dest.name, scores, flush=True)
    torch.save(model.state_dict(), dest / "final.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--streams", choices=("legacy","labels","separate"), default="legacy")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    p = args.paired / "records.jsonl"
    f = args.paired / "fold.csv"
    s = args.paired / "splits_hashfrag_ratios/hashfrag/split.csv"
    panel = read_panel(p)
    records, pairs = panel
    held = read_holdout(f, records)
    labels, groups = read_assignments(s)
    if len(records) != 50000 or len(held) != 10000:
        raise ValueError("Expected historical 50k panel")
    arms = {"saved": labels, "fixed_test": carve(labels, groups, 42)}
    counts = {arm: audit(panel, a, held) for arm, a in arms.items()}
    for role in ROLES:
        if counts["saved"][role] != counts["fixed_test"][role]:
            raise ValueError(f"Unmatched size: {role}")
    args.out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).parent
    # Archive DNA, fold IDs and initialization stay fixed for all comparisons.
    labels_rng, batch_rng = np.random.SeedSequence([1392,42]).spawn(2)
    if args.streams == "legacy":
        labels_rng = 42
    if args.streams != "separate":
        batch_rng = 42
    meta = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, text=True).strip(),
                python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                counts=counts, seed=42, epochs=20, mask="first-seen pair order", streams=args.streams,
                rng=dict(root=[1392,42], mask_child=0, batch_child=1, legacy_seed=42),
                sha256={str(q): hashlib.sha256(q.read_bytes()).hexdigest()
                        for q in (p, f, s, Path(__file__), here/"audit.py", here/"controls.py")})
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    x = torch.tensor([["ACGT".index(b) for b in r["sequence"]] for r in records.values()])
    x = nn.functional.one_hot(x, 4).flatten(1).float()
    gt = x.reshape(len(x),100,4).argmax(-1) >= 2
    masks = np.random.default_rng(labels_rng).integers(0, 2, size=(len(pairs), 100))
    by_id = {i: j for j, pair in enumerate(pairs) for i in pair}
    y = torch.from_numpy(masks[[by_id[i] for i in records]]).long()
    equal = (gt == y).sum(1)
    report = dict(rows=len(y), mean_agreement=float(equal.double().mean()/100),
                  perfect=int((equal==100).sum()), histogram=torch.bincount(equal,minlength=101).tolist(),
                  first=int(equal[0]))
    (args.out/"composition.json").write_text(json.dumps(report,indent=2)+"\n")
    for arm, a in arms.items():
        dest = args.out / arm
        dest.mkdir()
        (dest / "split.csv").write_text("ID|train_test|fold\n" +
            "".join(f"{i}|{a[i]}|{groups[i]}\n" for i in records))
        indices = {r: torch.tensor([j for j, i in enumerate(records) if a[i] == r])
                   for r in ROLES}
        run(x, y, indices, dest, batch_rng)


if __name__ == "__main__":
    main()
