"""Build disposable pipeline I/O fixtures. No measured expression or independent samples."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

STEM = "GCF_000005845.2_ASM584v2"
N = 37791


def genes(gff, length):
    seen = set()
    with gzip.open(gff, "rt") as inp:
        for line in inp:
            fields = line.rstrip().split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attrs = dict(a.split("=", 1) for a in fields[8].split(";") if "=" in a)
            tag = attrs["locus_tag"]
            anchor = int(fields[3] if fields[6] == "+" else fields[4])
            if not 100 < anchor <= length - 100:
                continue
            if tag in seen or fields[0] != "NC_000913.3":
                raise ValueError("Unexpected accession or duplicate locus")
            seen.add(tag)
            yield fields[:8], tag, attrs.get("gene", tag)


def inputs(raw, dest):
    for sub in ("gtf", "fna", "mpra"):
        (dest / sub).mkdir(parents=True)
    ref = dest / "fna" / (STEM + "_genomic.fna")
    with gzip.open(raw / "ecoli.fna.gz", "rb") as inp, ref.open("wb") as out:
        shutil.copyfileobj(inp, out)
    lines = ref.read_text().splitlines()
    if not lines[0].startswith(">NC_000913.3 ") or len("".join(lines[1:])) != 4641652:
        raise ValueError("Expected K-12 reference")
    loci = list(genes(raw / "ecoli.gff.gz", 4641652))
    if len(loci) <= 4000 or loci[0][1:] != ("b0001", "thrL"):
        raise ValueError("Expected K-12 annotation")
    with (dest / "expr_file_mappings.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "tpm", "genome"])
        for i, start in enumerate(range(0, N, len(loci))):
            name = f"IOrepeat{i:02}" if i else STEM
            if i:
                os.link(ref, dest / "fna" / (name + "_genomic.fna"))
            writer.writerow([f"IO{i}", name + ".csv", name])
            tags = []
            with (dest / "gtf" / (name + "_genomic.gtf")).open("w") as gtf:
                for fields, locus, symbol in loci[:N-start]:
                    tag = f"{name}-{locus}" if i else locus
                    tags.append(tag)
                    attr = f'gene_id "{tag}"; gene "{symbol}";'
                    print(*fields, attr, sep="\t", file=gtf)
            with (dest / "mpra" / (name + ".csv")).open("w", newline="") as target:
                csv.writer(target).writerows([tags, [start+k+0.25 for k in range(len(tags))]])
    return len(loci)


def build(raw, work):
    import sys
    sys.path.insert(0, str(work))
    from src.pipeline import adapt, id_gen, parse_target, parse_data, split_predict, split
    from src.pipeline.common import read_csv

    data = work / "prokaryotes"
    panel = work / "output" / "pipeline_prok"
    count = inputs(raw, data)
    ids = id_gen.run_id_gen(data / "gtf", gtf_column="gene", outdir=panel / "id_gen")
    targets = panel / "parse_target_merged"
    paths = parse_target.run_parse_target(data / "mpra", id_csv=ids, outdir=targets, to_type="caduceus")
    rows = read_csv(paths["predict_csv"])
    if len(rows) != N or any(float(row["predict_var1"]) != int(row["id"])-.75 for row in rows):
        raise ValueError("Unexpected join or missing target")
    print("All target joins verified", flush=True)
    marked = panel / "adapt_gene_pm100"
    adapt.run_adapt(data / "gtf", data / "fna", outdir=marked, id_csv=ids,
                    environment="gene", window={"pos1": -100, "pos2": 100})
    parsed = panel / "parse_data_caduceus"
    parse_data.run_parse_data(marked / "MARKED", outdir=parsed, to_type="caduceus")
    split_csv = split_predict.run_split_predict(outdir=panel / "split_predict_random",
                                                type="random", seed=42, id_csv=ids)
    split.run_split(split_csv, targets, parsed, outdir=panel / "split_caduceus",
                    strategy="traintestval", intersect_allow=False)
    if sum(1 for _ in (parsed / "PARSED").glob("*.ext")) != N:
        raise ValueError("Incomplete sequence set")
    info = {"commit": subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
            "warning": "I/O ONLY. Repeated K-12 annotations and synthetic target values.",
            "unique_loci": count, "rows": N, "inputs": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (raw / "ecoli.gff.gz", raw / "ecoli.fna.gz")}}
    (work / "IO_ONLY.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=False)
    with subprocess.Popen(["git", "archive", "HEAD"], stdout=subprocess.PIPE) as git:
        with tarfile.open(fileobj=git.stdout, mode="r|") as archive:
            archive.extractall(args.work, filter="data")
        if git.wait():
            raise RuntimeError("git archive failed")
    build(args.raw.resolve(), args.work.resolve())
