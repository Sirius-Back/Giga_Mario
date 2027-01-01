"""Reproduce the upper bounds before reverse placement in the frozen 300 bp screen."""
import csv
import hashlib
from pathlib import Path
import sys


def allocation(groups):
    visible = groups - (groups + 4) // 5
    return visible, (visible + 9) // 10, (3 * visible + 19) // 20


def main(path):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "3c46c91e1c328d2efab4075270481bda335a6af16a16360de37ca70e2d0cd428"
    with path.open() as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["width"] == "300"]
    assert len(rows) == 16 and all(int(r["unresolved"]) == 0 for r in rows)
    # Pooled fractions constrain the role totals, never the number in a particular band.
    assert min(g for g in range(300) if allocation(g)[1] >= 20) == 239
    print("stage\tpairs_lt70\tparents_lt70\tlargest_lt70\tparents_all\tvisible_all\tcalibration_all\tvalidation_all\tmax_lt70_validation")
    for step in ("spans", "intergenic", "unique_maf", "reciprocal"):
        low, = (r for r in rows if r["stage"] == step and r["band"] == "lt70")
        pooled, = (r for r in rows if r["stage"] == step and r["band"] == "all")
        bound = int(low["chains"])
        groups = int(pooled["chains"])
        visible, cal, val = allocation(groups)
        assert 0 <= bound <= groups and bound <= int(low["windows"])
        if step in ("intergenic", "unique_maf", "reciprocal"):
            assert bound < 34
        print(step, low["windows"], bound, low["largest"], groups, visible, cal, val,
              min(val, bound), sep="\t")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
