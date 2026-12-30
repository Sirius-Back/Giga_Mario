"""Evaluate the cattle-pig coordinate ceiling independently of any biological measurements."""
import argparse
from pathlib import Path

from rodent_primate_intervals import measure

SIDES = ("cattle", "pig")
CHROMS = tuple({f"chr{i}" for i in range(1, n+1)} for n in (29, 18))
CHAINS = {
    "bosTau9ToSusScr11.over.chain.gz": "34c35710b189b90f4ab4a1b4be10a835",
    "susScr11ToBosTau9.over.chain.gz": "9dd38ee3d10518f0a589dcafd842d26b",
}
GENES = {
    "bosTau9.refseq.gz": "5087d3f08ff6a8293327a94e26ad34ea16a5b6d2e3ed6961e179826fb86b9dea",
    "susScr11.refseq.gz": "847a7b6238d3db560408882705674da9143fe0999b1e370b444fa5eaab578e33",
}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    measure(args.sources, args.out, CHAINS, GENES, CHROMS, SIDES)
