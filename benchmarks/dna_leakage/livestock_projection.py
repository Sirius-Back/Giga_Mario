"""Upper bound from all six cattle/pig projections to archived human and mouse assemblies."""
import argparse
from pathlib import Path

from intervention import verified
from livestock_intervals import SIDES
from rodent_primate_projection import TARGETS, measure

PANEL = "fcc4065a840c3c365ec8a8b327c7ab2a0040f82e7a95bd4deb79963b77c3508e"
CHAINS = {
    ("cattle", "human"): ("bosTau9ToHg38.over.chain.gz", "5d45adddf93f11b1c042ea0262351bc1"),
    ("cattle", "mouse"): ("bosTau9ToMm10.over.chain.gz", "893564ed6b365cd63e33e6f739fd9406"),
    ("cattle", "mm39"): ("bosTau9ToMm39.over.chain.gz", "83a354f7fbcdc5582290e7152dc41593"),
    ("pig", "human"): ("susScr11ToHg38.over.chain.gz", "68fba5671c9266f628de0ab99d90c528"),
    ("pig", "mouse"): ("susScr11ToMm10.over.chain.gz", "2edbed9f36125e28274426d4b1549dd8"),
    ("pig", "mm39"): ("susScr11ToMm39.over.chain.gz", "e9dcfaeb79126aad773a5b46a9caaafd"),
}


def validate(info, scores, chains):
    if (info["candidates"] != PANEL or info["width"] != 300 or info["buffer"] != 5000 or
            info["counts"]["intergenic"] != 31850):
        raise ValueError("Changed livestock coordinates")
    joint = [r for r in scores if r["rule"] == "joint"]
    if len(joint) != 1 or int(joint[0]["groups"]) != 404 or int(joint[0]["pairs"]) != 31850:
        raise ValueError("Unexpected coordinate capacity")
    if set(chains) != {(s, t) for s in SIDES for t in TARGETS}:
        raise ValueError("Need both projections to every target")


def run(sources, intervals, archive, out):
    info, scores = verified(intervals)
    validate(info, scores, CHAINS)
    measure(sources, intervals, archive, out, SIDES, PANEL, CHAINS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "intervals", "archive", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    run(**vars(p.parse_args()))
