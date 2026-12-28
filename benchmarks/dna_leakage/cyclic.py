"""Re-score the challenge with a rotation-invariant neighbour and grouping."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit import allocate
from controls import macro_f1
from stress import graph_groups
from zsv import integrity, metrics, save


def circular(x, dev):
    """Max positional matches for all rotations, direct and reverse complement."""
    basis = np.eye(4, dtype=np.float32)
    ref = basis[x[dev]].reshape(len(dev), -1)
    direct = np.zeros((len(x), len(dev)), dtype=np.float32)
    both = direct.copy()
    for seq, target in ((x, direct), (3-x[:, ::-1], both)):
        feat = basis[seq]
        for offset in range(x.shape[1]):
            shifted = np.roll(feat, offset, axis=1).reshape(len(x), -1)
            np.maximum(target, shifted @ ref.T, out=target)
    return direct, np.maximum(direct[dev], both[dev])


def experiment(src, out, seed):
    with np.load(src/f"{seed}_0/panel.npz") as p:
        x, y, family = (p[k] for k in ("x", "y", "family"))
    dev = np.flatnonzero(family < 800)
    direct, both = circular(x, dev)
    groups = graph_groups(both, 50)
    targets = {"test":160, "val":160, "train":1280}
    allocation = allocate(groups, targets, seed)
    if any(abs(Counter(allocation.values())[r]-v)>16 for r,v in targets.items()):
        raise ValueError("Infeasible cyclic quotas")
    cyclic = np.full(len(x), "zsv", dtype="U5")
    cyclic[dev] = [allocation[i] for i in range(len(dev))]
    np.savez_compressed(out/f"{seed}.npz", roles=cyclic, dev=dev,
                        groups=[groups[i] for i in range(len(dev))])
    for shift in (0,10):
        folder = src/f"{seed}_{shift}"
        with np.load(folder/"panel.npz") as panel:
            seq = panel["x"]
            expected = x.copy()
            first = np.unique(family,return_index=True)[1]
            expected[first] = np.roll(x[first], shift, axis=1)
            for a,b in ((seq,expected),(panel["y"],y),(panel["family"],family)):
                np.testing.assert_array_equal(a,b)
        dna = {i:"".join("ACGT"[j] for j in v) for i,v in enumerate(seq)}
        for name in ("cyclic_50","aligned_50","random","hf_w5_t20","hf_w5_t15","hf_w7_t15"):
            path = folder/f"{name}.npz"
            if name == "cyclic_50":
                roles = cyclic
            elif path.exists():
                with np.load(path) as old:
                    roles = old["roles"]
            else:
                if (name,shift) != ("hf_w5_t15",10):
                    raise FileNotFoundError(path)
                yield dict(seed=seed, shift=shift, method=name, status="infeasible")
                continue
            np.testing.assert_array_equal(roles == "zsv", family >= 800)
            check = integrity(dna, dict(enumerate(family)), dict(enumerate(roles)))
            cols = np.flatnonzero(roles[dev]=="train")
            pred = y[dev[cols[direct[:,cols].argmax(1)]]]
            scores = metrics(**{r:macro_f1(y[roles==r],pred[roles==r],2)
                                for r in ("train","val","test","zsv")})
            yield dict(seed=seed, shift=shift, method=name, status="ok", **check, **scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    for seed in range(501,506):
        rows.extend(experiment(args.challenge,args.out,seed))
        print(seed,len(rows),flush=True)
    save(args.out,rows,model="cyclic_1nn",rate=.4,challenge=str(args.challenge))
