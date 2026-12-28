"""Audit rare-site scores on saved folds, and refit with train-only weighting."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch import nn

from audit import read_panel, read_assignments
from controls import macro_f1
from windows import run_models
from zsv import save, integrity


def describe(y, p):
    truth, positive = y.ravel(), p.ravel() > .5
    tp = int(truth[positive].sum())
    n, calls = int(truth.sum()), int(positive.sum())
    if not 0 < n < truth.size or not np.isfinite(p).all():
        raise ValueError("Invalid classification scores")
    return dict(prevalence=float(truth.mean()), positives=n, calls=calls, tp=tp,
                recall=tp/n, positive_f1=2*tp/(n+calls), ap=average_precision_score(truth,p.ravel()),
                macro_f1=macro_f1(truth,positive,2), no_recall=int(tp==0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "windows", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    panels = sorted(args.windows.glob("*/split.csv"))
    if len(panels) != 20:
        raise ValueError("Expected 20 saved folds")
    for path in panels:
        d = path.parent
        org, level, arm = d.name.rsplit("_", 2)
        rec, _ = read_panel(args.root/"panels"/f"{org}_damage_{level}.jsonl")
        labels, groups = read_assignments(path)
        excluded = args.windows/f"{org}_excluded.txt"
        if excluded.exists():
            dropped = set(excluded.read_text().splitlines())
            if dropped != rec.keys()-labels.keys():
                raise ValueError("Unexplained exclusions")
            rec = {i:r for i,r in rec.items() if i not in dropped}
        integrity({i:r["sequence"] for i,r in rec.items()}, groups, labels)
        weighted = args.out/d.name
        weighted.mkdir()
        scores = dict(run_models(rec, labels, weighted, weighted=True))
        x = torch.tensor([["ACGT".index(c) for c in r["sequence"]] for r in rec.values()])
        x = nn.functional.one_hot(x, 4).flatten(1).float()
        for source in (d,weighted):
            model = nn.Sequential(nn.Linear(1024,512), nn.ReLU(), nn.Linear(512,512),
                                  nn.Unflatten(1,(256,2)))
            model.load_state_dict(torch.load(source/"model.pt", weights_only=True))
            model.eval()
            role_scores = {}
            for role in ("train","val","test","zsv"):
                stored = np.load(source/f"{role}.npz")
                idx = stored["index"]
                np.testing.assert_array_equal(idx, [j for j,i in enumerate(rec) if labels[i]==role])
                with torch.no_grad():
                    logits = torch.cat([model(x[q]) for q in torch.tensor(idx).split(256)])
                np.testing.assert_array_equal(logits.argmax(-1).numpy(),stored["pred"])
                prob = logits.double().softmax(-1)[:,:,1].numpy()
                role_scores[role] = describe(stored["y"],prob)
                if source == weighted and not np.isclose(role_scores[role]["macro_f1"],scores["mlp"][role]):
                    raise ValueError("Reload mismatch")
            for role, result in role_scores.items():
                rows.append(dict(panel=org, level=level, split=arm, weighted=int(source==weighted),
                                 role=role, **result,
                                 gap=result["macro_f1"]-role_scores["zsv"]["macro_f1"],
                                 ap_gap=result["ap"]-role_scores["zsv"]["ap"]))
        print(d.name,"checked",flush=True)
    import sklearn
    save(args.out,rows,sklearn=sklearn.__version__, torch=torch.__version__, seed=42)


if __name__ == "__main__":
    main()
