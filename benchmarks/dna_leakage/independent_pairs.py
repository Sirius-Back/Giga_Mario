"""Count new NCBI orthologue candidates using identity and coordinates only."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

from external_tissue import INVENTORY
from frozen_tissue import EXTERNAL, COHORT
from replication_capacity import CANDIDATES
from tissue_data import MGI, GENOMES, check, curated
from tissue_panels import INPUT
from windows import Components

TAX = {"9606": "human", "10090": "mouse"}
GENE_INFO = {
    "9606": ("Homo_sapiens", "53aa5776707e8ba17d3a5e4d4599e8cfe464c07ca761aab62adacaa7d305caaf"),
    "10090": ("Mus_musculus", "8b68c60cba767705ccb66848ba0aeb50d287373d29819f8adcc9d20d3d25fd3a"),
}
FULL = "e6e327ae10f4a1cad43861516394bec06b877825a4b4de3cd08dd4e4f2090ea8"
PAIRS = "5a6b9adfcb22d991649b6d3eb6f4dccc4c2eedf408f4cf3af94c847b9819df02"


def extract(snapshot, out):
    check(snapshot, FULL, "sha256")
    with gzip.open(snapshot, "rb") as f, out.open("xb") as dest:
        dest.write(next(f))
        for line in f:
            if line.startswith((b"9606\t", b"10090\t")):
                fields = line.split(b"\t")
                if {fields[0], fields[3]} == {b"9606", b"10090"}:
                    dest.write(line)
    check(out, PAIRS, "sha256")


def orthologues(rows):
    by_gene = defaultdict(set)
    unique = set()
    for tax, gene, kind, other, partner in rows:
        if {tax, other} != set(TAX) or kind != "Ortholog" or not gene.isdigit() or not partner.isdigit():
            raise ValueError("Invalid NCBI relation")
        x, y = (gene, partner) if tax == "9606" else (partner, gene)
        unique.add((x, y))
        by_gene[x].add(y)
        by_gene[y].add(x)
    return unique, sorted((x, y) for x, y in unique if len(by_gene[x]) == len(by_gene[y]) == 1)


def metadata(path, tax):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["#tax_id"] != tax:
                continue
            aliases = set(r["Synonyms"].split("|")) | {r["Symbol_from_nomenclature_authority"]}
            ensembl = {s[8:].split(".")[0] for s in r["dbXrefs"].split("|") if s.startswith("Ensembl:ENS")}
            yield r["GeneID"], (TAX[tax], r["Symbol"], r["type_of_gene"], ensembl,
                                aliases - {"", "-", r["Symbol"]})


def rows(path):
    with path.open(encoding="utf-8") as f:
        yield from csv.DictReader(f, delimiter="\t")


def history(path, fields):
    """Materialize only identifier columns, even for the historical cohort tables."""
    with path.open(encoding="utf-8") as f:
        records = csv.reader(f, delimiter="\t")
        names = next(records)
        cols = [names.index(k) for k in fields]
        return [{k: row[i] for k, i in zip(fields, cols)} for row in records]


def join(uf, *keys):
    for k in keys:
        uf.parent.setdefault(k, k)
        uf.link(keys[0], k)


def graph(inventory, candidates, mgi, info, pairs, tissue, *, trace=None):
    uf = Components([]) if trace is None else trace
    visited, seen, known = set(), set(), set()
    screened = {r["family"] for r in candidates}
    for sp, symbol, gene, family, used in inventory:
        if sp not in TAX.values() or used not in ("0", "1"):
            raise ValueError("Invalid archive")
        join(uf, "f:"+family, "e:"+gene, sp+":"+symbol)
        known.add("f:"+family)
        if used == "1" or family in screened:
            visited.add("f:"+family)
            seen.add((sp, symbol))
    if not {"f:"+f for f in screened} <= known:
        raise ValueError("Unknown screened family")
    for r in mgi:
        sp = TAX.get(r["NCBI Taxon ID"])
        if sp and r["EntrezGene ID"].isdigit():
            join(uf, "m:"+r["DB Class Key"], "n:"+r["EntrezGene ID"], sp+":"+r["Symbol"])
    for gene, (sp, symbol, _, stable, _) in info.items():
        join(uf, "n:"+gene, sp+":"+symbol, *("e:"+s for s in stable))
    for x, y in pairs:
        join(uf, "n:"+x, "n:"+y)
    raw = set()
    for r in tissue:
        key = "m:"+r["mgi"]
        join(uf, key, r["species"]+":"+r["symbol"])
        raw.add(key)
        seen.add((r["species"], r["symbol"]))
    roots = lambda ids: {uf.find(k) for k in ids}
    return uf, roots(visited), roots(raw), roots(known), seen


def promoter(record, transcripts):
    sp, name, _, _, _ = record
    options = transcripts[sp].get(name, [])
    if len({(r[2], r[4]) for r in options}) != 1:
        return None
    _, tx, chrom, tss, strand = min(options)
    return dict(transcript=tx, chrom=chrom, start=tss-(150 if strand=="+" else 149), strand=strand)


def screen(all_edges, pairs, info, links, transcripts):
    uf, prior, raw, known, seen = links
    stages = ("all_pairs","unique_partners","resolved","protein_coding","curated_NM",
              "outside_used_and_screened","outside_raw_tissue","alias_clear","outside_inventory")
    counts = Counter(all_pairs=len(all_edges), unique_partners=len(pairs))
    records = []
    for x, y in pairs:
        if not (x in info and y in info):
            continue
        a, b = info[x], info[y]
        if (a[0], b[0]) != ("human", "mouse"):
            raise ValueError("Taxon mismatch")
        counts["resolved"] += 1
        if not a[2] == b[2] == "protein-coding":
            continue
        counts["protein_coding"] += 1
        h, m = promoter(a, transcripts), promoter(b, transcripts)
        if not h or not m:
            continue
        counts["curated_NM"] += 1
        group = uf.find("n:"+x)
        if group in prior:
            continue
        counts["outside_used_and_screened"] += 1
        if group in raw:
            continue
        counts["outside_raw_tissue"] += 1
        if any((row[0], s) in seen for row in (a, b) for s in row[4]):
            continue
        counts["alias_clear"] += 1
        counts["outside_inventory"] += int(group not in known)
        for gene, rec, coord in ((x, a, h), (y, b, m)):
            records.append(dict(human=x, mouse=y, group=group, outside=int(group not in known),
                                species=rec[0], gene=gene, symbol=rec[1], **coord))
    return [dict(stage=s, pairs=counts[s]) for s in stages], records


def old_links(base, ext, uf, tissue):
    def group(r):
        return uf.find("e:"+r["gene"])
    old = {group(r) for r in base}
    markers = {"m:"+r["mgi"] for r in tissue}
    raw = {uf.find(m) for m in markers}
    names = {(r["species"], r["symbol"]) for r in tissue}
    result = []
    for sp in ("human", "mouse"):
        a = [r for r in ext if r["species"] == sp]
        result.append(dict(species=sp, queries=len(a), development=sum(group(r) in old for r in a),
                           raw_tissue=sum(group(r) in raw for r in a),
                           same_raw_symbol=sum((sp,r["symbol"]) in names for r in a),
                           groups=len({group(r) for r in a})))
    return result


def write(path, data, columns=None):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(data[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def connect(ncbi, mgi, inventory, candidates, tissue, base, external, *, trace=None):
    inputs = {mgi:MGI, inventory:INVENTORY, candidates:CANDIDATES, tissue:INPUT,
              base:COHORT, external:EXTERNAL, ncbi/"pairs.tsv":PAIRS}
    for name, digest in GENE_INFO.values():
        inputs[ncbi/(name+".gene_info.gz")] = digest
    for path, digest in inputs.items():
        check(path, digest, "sha256")
    with (ncbi/"pairs.tsv").open() as f:
        next(f)
        edges, pairs = orthologues(csv.reader(f, delimiter="\t"))
    ids = {x for e in edges for x in e}
    info = {}
    for tax, (name, _) in GENE_INFO.items():
        for gene, record in metadata(ncbi/(name+".gene_info.gz"), tax):
            if gene in ids or record[3]:
                if gene in info:
                    raise ValueError("Duplicate GeneID")
                info[gene] = record
    a = history(tissue, ("species", "symbol", "mgi"))
    b = history(candidates, ("family",))
    with inventory.open(encoding="utf-8") as f:
        links = graph(csv.reader(f, delimiter="\t"), b, rows(mgi), info, edges, a, trace=trace)
    fields = ("gene","species","symbol")
    previous = old_links(history(base, fields), history(external, fields), links[0], a)
    return edges, pairs, info, links, previous


def run(ncbi, mgi, inventory, candidates, tissue, base, external, refs, out):
    edges, pairs, info, links, previous = connect(ncbi, mgi, inventory, candidates, tissue, base, external)
    transcripts = {}
    for sp, (name, _, _, digest) in GENOMES.items():
        ref = refs/(name+".refseq.gz")
        check(ref, digest)
        transcripts[sp] = curated(ref, sp)
    counts, records = screen(edges, pairs, info, links, transcripts)
    out.mkdir()
    d = dict(counts_sha256=write(out/"counts.tsv", counts),
             old_sha256=write(out/"old.tsv", previous),
             coordinates_sha256=write(out/"coordinates.tsv", records,
                                      "human mouse group outside species gene symbol transcript chrom start strand".split()),
             groups=len({r["group"] for r in records}), full_sha256=FULL,
             pairs_sha256=PAIRS, old_inventory=INVENTORY, source="NCBI Gene 2026-12-29",
             note="Upper bounds before sequence, alignment, exposure and donor checks. No target data used.")
    (out/"manifest.json").write_text(json.dumps(d, indent=2)+"\n", encoding="utf-8")
    print(counts, previous, d["groups"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, params in [("extract", "snapshot out"),
                         ("audit", "ncbi mgi inventory candidates tissue base external refs out")]:
        p = sub.add_parser(name)
        for arg in params.split():
            p.add_argument("--"+arg, required=True, type=Path)
    opts = vars(parser.parse_args())
    (extract if opts.pop("action") == "extract" else run)(**opts)
