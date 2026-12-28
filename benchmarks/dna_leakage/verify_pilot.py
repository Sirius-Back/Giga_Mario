"""Independent read-back of saved training outputs. Run in the benchmark checkout."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

from train_probe import Probe, partition, make_panel
from audit import read_panel, read_assignments

torch.set_num_threads(2)


def f1(y, yhat):
    scores = []
    for c in (0, 1):
        a, b = y == c, yhat == c
        scores.append(2 * (a & b).sum() / max(1, a.sum() + b.sum()))
    return float(np.mean(scores))


def close(a, b):
    if not np.isclose(a, b, atol=1e-10, rtol=0):
        raise ValueError(f"{a} vs {b}")


def check_models(root):
    rows = list(csv.DictReader((root / "metrics.tsv").open(), delimiter="\t"))
    keys = {(r["seed"], r["exposure"], r["arch"], r["objective"], r["head"]): r for r in rows}
    assert len(keys) == len(rows) == 80
    for seed in range(201, 206):
        panel = make_panel(seed)
        for exposure in ("absent", "present"):
            reference = partition(panel, exposure == "present")
            for arch in ("mlp", "local_cnn"):
                for objective in ("mask", "base", "joint"):
                    d = root / f"{seed}_{exposure}_{arch}_{objective}"
                    net = Probe(arch)
                    net.load_state_dict(torch.load(d/"final.pt", weights_only=True, map_location="cpu"))
                    net.eval()
                    hist = json.loads((d/"epochs.json").read_text())
                    assert [e["epoch"] for e in hist] == list(range(1, 31))
                    for role, (x, y, ids) in reference.items():
                        files = np.load(d/f"{role}.npz")
                        np.testing.assert_array_equal(files["family"], ids)
                        with torch.no_grad():
                            predicted = net(x).argmax(2).numpy()
                        for j, head in enumerate(files["heads"]):
                            h = ["mask", "base"].index(head)
                            np.testing.assert_array_equal(files["y"][:, j], y[:, h].numpy())
                            np.testing.assert_array_equal(files["prediction"][:, j], predicted[:, h])
                            score = f1(y[:, h].numpy(), predicted[:, h])
                            close(score, hist[-1][role+"_"+head])
                            close(score, float(keys[(str(seed), exposure, arch, objective, head)][role]))
    print("60 fitted probes, 80 head records, 4 partitions per fit verified")


def check_replay(root, paired):
    records, pairs = read_panel(paired/"records.jsonl")
    x = torch.tensor([["ACGT".index(b) for b in r["sequence"]] for r in records.values()])
    onehot = nn.functional.one_hot(x, 4).flatten(1).float()
    archive = json.loads((paired/"models_hashfrag_ratios/summary.json").read_text())["hashfrag"]
    info = json.loads((root / "manifest.json").read_text())
    mode = info.get("streams","legacy")
    if mode not in ("legacy","labels","separate"):
        raise ValueError(mode)
    stream = 42 if mode == "legacy" else np.random.SeedSequence([1392,42],spawn_key=(0,))
    rng = np.random.default_rng(stream)
    masks = {p[0]: rng.integers(0, 2, 100) for p in pairs}
    targets = {i: masks[a] for a, b in pairs for i in [a, b]}
    y = np.stack([targets[i] for i in records])
    if "streams" in info:
        report = json.loads((root/"composition.json").read_text())
        agreement = np.sum(y == (x.numpy() >= 2), axis=1)
        np.testing.assert_array_equal(report["histogram"],np.bincount(agreement,minlength=101))
        assert report["perfect"] == int((agreement==100).sum())
        close(report["mean_agreement"],float(agreement.mean()/100))
    split = {}
    for arm in ("saved", "fixed_test"):
        d = root / arm
        split[arm], groups = read_assignments(d/"split.csv")
        if arm == "fixed_test":
            for role in ("test", "zsv"):
                assert all((v == role) == (split["saved"][i] == role) for i, v in split[arm].items())
            assert len({(g, split[arm][i]) for i,g in groups.items()}) == len(set(groups.values()))
        hist = json.loads((d/"metrics.json").read_text())
        assert len(hist["epochs"]) == 20
        model = nn.Sequential(nn.Linear(400, 1024), nn.ReLU(), nn.Linear(1024, 1024),
                              nn.ReLU(), nn.Linear(1024, 200), nn.Unflatten(1, (100, 2)))
        model.load_state_dict(torch.load(d/"final.pt", weights_only=True, map_location="cpu"))
        model.eval()
        for role in ("train", "val", "test", "zsv"):
            idx = np.array([j for j,i in enumerate(records) if split[arm][i] == role])
            f = np.load(d/f"{role}.npz")
            np.testing.assert_array_equal(idx, f["index"])
            np.testing.assert_array_equal(y[idx], f["truth"])
            with torch.no_grad():
                pred = torch.cat([model(onehot[q]).argmax(-1) for q in torch.tensor(idx).split(512)]).numpy()
            np.testing.assert_array_equal(pred, f["pred"])
            close(f1(y[idx], pred), hist["epochs"][-1][role])
            if role == "train":
                train = idx
                continue
            nn_idx = np.load(d/f"{role}_neighbor.npy")
            assert np.isin(nn_idx, train).all()
            for j in [0, len(idx)//2, len(idx)-1]:
                assert train[(x[train] == x[idx[j]]).sum(1).argmax().item()] == nn_idx[j]
            close(f1(y[idx], y[nn_idx]), hist["nearest"][role])
            if arm == "saved" and mode == "legacy":
                close(hist["nearest"][role], archive["nearest_neighbor"][role]["f1"])
    print(mode, "2 fitted MLPs, all saved predictions and 18 neighbor queries verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    check_replay(Path(sys.argv[1]), Path(sys.argv[2]))
    if len(sys.argv)>3:
        check_models(Path(sys.argv[3]))
