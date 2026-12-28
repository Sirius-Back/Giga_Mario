"""Sample a size control from the first study, preserving its original ZSV boundary."""
import argparse
from collections import Counter
from pathlib import Path
import random

from intervention import verified
from zsv import save


def subsample(rows, n, seed=1440):
    if n < 5 or n % 5:
        raise ValueError("Expected equal fifths")
    rng = random.Random(seed)
    chosen = set()
    for kind in ("ortholog","paralog"):
        for j in range(5):
            for held, count in [(0, 4*n//5), (1, n//5)]:
                families = Counter(r["family"] for r in rows if r["kind"] == kind
                                   and int(r["panel"]) == j and int(r["external"]) == held)
                if set(families.values()) != {2}:
                    raise ValueError("Broken pair")
                chosen.update(rng.sample(sorted(families), count))
    if len(chosen) != 10*n:
        raise ValueError("Family reused")
    return [r for r in rows if r["family"] in chosen]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","match","out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    m, rows = verified(args.source)
    second, _ = verified(args.match)
    n = second["pairs_per_panel"]
    sub = subsample(rows, n)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out, sub, pairs_per_panel=n, seed=1440, source=m["scores_sha256"],
         match=second["scores_sha256"])
