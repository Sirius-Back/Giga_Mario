"""Verify both endpoint records of each protein orthologue against Ensembl 113 SQL."""
from collections import defaultdict
import csv
import gzip

from liver_edges import NEW, digest


GENOMES = {"211": "sus_scrofa", "240": "felis_catus", "473": "canis_lupus_familiaris"}
COMPARISONS = {
    "105103": ("41289", {"211", "240"}),
    "147139": ("83225", {"240", "473"}),
    "147757": ("84103", {"211", "473"}),
}
TABLES = {"gene_member", "seq_member", "homology", "homology_member"}


def tab(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        yield from csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)


def check_comparisons(root, meta, catalog):
    db = meta/"genome_db.txt.gz"
    mlss = catalog/"method_link_species_set.txt.gz"
    species = root/"species_set.txt.gz"
    for path, sha in (
        (db, "41aed97381eaef71afa86c9c53d08efc5df63630dfafe1b28d216ab0ac4f0642"),
        (mlss, "7dc2234043c834438d0a1ee5d3ae39dfadf8da510c38cf78aec3f56646e95ec1"),
        (species, "b1d812883e26aaeea1cffc532eee059aadf3d3b929c600c0713fd18f5f68fb67"),
    ):
        if digest(path) != sha:
            raise ValueError("Unexpected release table "+path.name)
    observed = {r[0]: (r[2], r[3]) for r in tab(db) if r[0] in GENOMES}
    if observed != {i: (sp, NEW[sp][0]) for i, sp in GENOMES.items()}:
        raise ValueError("Assembly mismatch")
    sets = defaultdict(set)
    for k, v in tab(species):
        sets[k].add(v)
    links = {r[0]: (r[2], sets[r[2]]) for r in tab(mlss) if r[1] == "201" and r[0] in COMPARISONS}
    if links != COMPARISONS:
        raise ValueError("Wrong orthologue comparisons")


def index(rows):
    by_id = {}
    for key, *data in rows:
        if not key.isdigit() or key in by_id:
            raise ValueError("Duplicate or invalid SQL key")
        by_id[key] = data
    return by_id


def reconstruct(genes, seqs, homologs, members):
    genes, seqs, homologs = map(index, (genes, seqs, homologs))
    grouped = defaultdict(list)
    for hid, gene, seq in members:
        grouped[hid].append((gene, seq))
    if grouped.keys() != homologs.keys():
        raise ValueError("Unmatched homology IDs")
    result = {}
    for hid, (mlss, kind, high) in homologs.items():
        if mlss not in COMPARISONS or kind != "ortholog_one2one" or high != "1":
            raise ValueError("Wrong homology type or confidence")
        endpoints = []
        genomes = set()
        types = set()
        for gene, seq in grouped[hid]:
            stable, genome, biotype = genes[gene]
            protein, source, seq_genome, owner = seqs[seq]
            if genome != seq_genome or owner != gene or not stable or not protein:
                raise ValueError("Inconsistent sequence member")
            genomes.add(genome)
            types.add(source)
            endpoints.append(((GENOMES[genome], stable), protein))
        if len(endpoints) != 2 or genomes != COMPARISONS[mlss][1]:
            raise ValueError("Expected two different genomes per relation")
        if types == {"ENSEMBLTRANS"}:
            continue
        if types != {"ENSEMBLPEP"}:
            raise ValueError("Mixed or unsupported sequence sources")
        left, right = sorted(endpoints)
        result[left, right, hid] = mlss
    if set(result.values()) != set(COMPARISONS):
        raise ValueError("Missing protein comparison")
    return result


def load(root, meta, catalog):
    check_comparisons(root, meta, catalog)
    receipts = {}
    for filename, names in (
        ("verified.sha256", {k+".txt.gz" for k in TABLES | {"species_set"}}),
        ("selected.sha256", {k+".selected.tsv" for k in TABLES}),
    ):
        lines = [line.split() for line in (root/filename).read_text().splitlines()]
        if len(lines) != len(names) or {n for h, n in lines} != names:
            raise ValueError("Incomplete SQL receipt")
        for h, name in lines:
            if name.endswith(".tsv") and digest(root/name) != h:
                raise ValueError("Changed SQL extract")
            receipts[name] = h
    result = reconstruct(*(tab(root/(name+".selected.tsv")) for name in
                           ("gene_member", "seq_member", "homology", "homology_member")))
    return result, receipts
