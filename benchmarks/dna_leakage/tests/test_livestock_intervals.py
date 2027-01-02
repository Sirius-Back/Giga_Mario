import csv
import gzip
import hashlib

import pytest

from livestock_intervals import CHROMS, SIDES
from rodent_primate_intervals import connect, measure


def test_distinct_assemblies():
    assert "chr29" in CHROMS[0] and "chr19" not in CHROMS[1]
    with pytest.raises(ValueError):
        connect([], "joint", ("pig", "pig"))


def test_asymmetric_reciprocal_inputs(tmp_path):
    chains, annotations = {}, {}
    chroms = ({"chr29"}, {"chr18"})
    for i, (src, dst) in enumerate((("chr29", "chr18"), ("chr18", "chr29"))):
        path = tmp_path / (SIDES[i]+".chain.gz")
        with gzip.open(path, "wt") as f:
            f.write(f"chain 100 {src} 30000 + 10000 10400 {dst} 30000 + 10000 10400 1\n400\n")
        chains[path.name] = hashlib.md5(path.read_bytes()).hexdigest()
        path = tmp_path / (SIDES[i]+".refseq.gz")
        with gzip.open(path, "wt") as f:
            f.write(f"1\tgene\t{src}\t+\t500\t1500\n")
        annotations[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = tmp_path/"out"
    measure(tmp_path,out,chains,annotations,chroms,SIDES)
    with (out/"candidates.tsv").open() as f:
        row, = csv.DictReader(f, delimiter="\t")
    assert row["cattle"] == "chr29" and row["pig"] == "chr18"
    assert row["start_cattle"] == row["start_pig"] == "10050"
