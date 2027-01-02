"""Count potential new protein families for liver transfer before constructing promoters."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
from itertools import combinations
from pathlib import Path
import subprocess

from windows import Components
from zsv import save

OLD = {
    "homo_sapiens": "9f253c2a23c5f65f4a0f65e68b5472ac2b6b8e716401aec990583b2fd0184184",
    "mus_musculus": "2ed83863da52c1147e9dbc63fd7da498d264f5d3b7ef945647212a745c73fda4",
    "danio_rerio": "eb98a475fb82233b0daff81f3bc659404ef94ecc14a63d07318ab30ba6809ed7",
    "caenorhabditis_elegans": "c90fd8ea9710a4c1748d95d625f08ea6685320b15bff478bfea999acd6980d78",
    "drosophila_melanogaster": "63c2f831c8e7f01aab7b427c4a51642e1e7d2103880fc4864509e6c49c8ae95d",
    "oryzias_latipes": "467d425760f0e015529b7cea60779ff6525d33d1c11c45a66e53b67884af55f4",
    "gasterosteus_aculeatus": "27db3053f2131c69a6f93b4a9fb9d2c97b732f31ace6f70d9a7f67f04dcf6de8",
    "gallus_gallus": "3c9482ef7ab1703e0c95e7574f8508df99ba6626dd8a01a3639e3b970a3772ca",
    "meleagris_gallopavo": "8a3d7004265adfab1cc3a933a69468ea44bf19ce7f8e35bf390be8734f5f1a31"
}
NEW = {
    "canis_lupus_familiaris": ("ROS_Cfam_1.0", 16129, 571073),
    "felis_catus": ("Felis_catus_9.0", 19382, 484873),
    "sus_scrofa": ("Sscrofa11.1", 21607, 727930),
}
PANELS = {
    "03/compara": "aaabd58ac66302a75bec8e405ff7ab6b6cc698e99f6658c2482e4154f9ce95e6",
    "03/fish": "b383a52f0fa0547c5d4f23cd63d7f0172ab9faa35eade0c68e5fb87f3dab0b33",
    "04/rna": "e326ba1e4eca00746321b8f934673924fb9bf21a80ca44ab058d1518c8667146",
    "04/expanded_fixed": "d9de2314acc8008e4182c6f2ebb6da60bd9bc81c141df939e2630903dbbbc494",
    "05/nine": "6b40d8791834dc0a51cacbb9f98117bfb9d189d0390531ecac1f95996661ea15",
    "06/panels": "7911d93e20f885de887230df31fc5ac9c666f03df9310bde60073ec0e97c1d3a",
    "08/external": "fad9c033e80fb4818d67ba2535c9f2856dfb085f5134e0c4a11f118882462600",
    "08/candidates": "761005f3df1809b27b59ef70e3f6c9c57acb72c5d84d27ca3997381231bada8d",
}
HEADER = ("gene_stable_id protein_stable_id species identity homology_type homology_gene_stable_id "
          "homology_protein_stable_id homology_species homology_identity dn ds goc_score "
          "wga_coverage is_high_confidence homology_id").split()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources(base, root):
    db = root/"genome_db.txt.gz"
    if digest(db) != "41aed97381eaef71afa86c9c53d08efc5df63630dfafe1b28d216ab0ac4f0642":
        raise ValueError("Unexpected genome inventory")
    with gzip.open(db, "rt") as f:
        builds = [line.split("\t")[2:4] for line in f]
    receipts = [line.split() for line in (root/"inputs.sha256").read_text().splitlines()]
    hashes = {name: h for h, name in receipts}
    if len(receipts) != 4 or hashes.get(db.name) != digest(db):
        raise ValueError("Incomplete download receipt")
    files = {}
    for sp, (assembly, checksum, blocks) in NEW.items():
        path = root/(sp+".tsv")
        sums = subprocess.check_output(["sum", "-r", str(path)], text=True).split()
        if ([a for s, a in builds if s == sp] != [assembly] or
                tuple(map(int, sums[:2])) != (checksum, blocks) or hashes.get(path.name) != digest(path)):
            raise ValueError("Unexpected Compara table for "+sp)
        files[sp] = path
    for folder in ("03/ensembl113", "04/outgroups", "05/vertebrates"):
        for path in (base/("20261228_v"+folder)).glob("*.Compara.113.protein_default.homologies.tsv"):
            sp = path.name.split(".")[0]
            if sp in files or digest(path) != OLD.get(sp):
                raise ValueError("Changed historical source "+sp)
            files[sp] = path
    if files.keys() != OLD.keys() | NEW.keys():
        raise ValueError("Missing homology table")
    return files, hashes


def history(base):
    result = set()
    for folder, sha in PANELS.items():
        path = base/("20261228_v"+folder)/"scores.tsv"
        if digest(path) != sha:
            raise ValueError("Changed panel "+folder)
        with path.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                sp = {"human": "homo_sapiens", "mouse": "mus_musculus"}.get(r["species"], r["species"])
                if sp not in OLD or not r["gene"]:
                    raise ValueError("Unknown historical gene")
                result.add((sp, r["gene"].split(".")[0]))
    return result


def edges(files):
    for sp, path in files.items():
        with path.open() as f:
            if next(f).rstrip("\n").split("\t") != HEADER:
                raise ValueError("Changed column order")
            for line in f:
                r = line.rstrip("\n").split("\t")
                if len(r) != 15 or r[2] != sp:
                    raise ValueError("Invalid source species or line in "+sp)
                if r[7] in files:
                    yield (sp, r[0]), (r[7], r[5]), r[4], r[13], r[14], r[1], r[6]


def summarize(stream, prior, member_keys=None):
    graph = Components([])
    observations = defaultdict(set)
    for a, b, kind, high, hid, pa, pb in stream:
        if not a[1] or not b[1]:
            raise ValueError("Empty gene")
        graph.parent.setdefault(a, a)
        graph.parent.setdefault(b, b)
        graph.link(a, b)
        if a[0] == b[0] or a[0] not in NEW or b[0] not in NEW:
            continue
        if kind == "ortholog_one2one" and high == "1":
            if not hid.isdigit() or pa in ("", "NULL") or pb in ("", "NULL"):
                raise ValueError("Missing orthology identifier")
            key = ((a, pa), (b, pb)) if a < b else ((b, pb), (a, pa))
            dirs = observations[key + (hid,)]
            if a[0] in dirs:
                raise ValueError("Duplicate directed record")
            dirs.add(a[0])
    if member_keys is not None and observations.keys() != member_keys.keys():
        raise ValueError("SQL and TSV protein orthologues disagree")
    old = {graph.find(a) for a in graph.parent if a[0] in OLD}
    seen = {graph.find(a) for a in prior if a in graph.parent}
    counts = []
    for left, right in combinations(sorted(NEW), 2):
        pair = (left, right)
        candidates = defaultdict(list)
        for ((a, _), (b, _), _), dirs in observations.items():
            if (a[0], b[0]) == pair:
                candidates[a, b].append(dirs)
        if member_keys is None:
            both = [(a, b) for (a, b), dirs in candidates.items() if dirs == [set(pair)]]
        else:
            if any(len(dirs) != 1 for dirs in candidates.values()):
                raise ValueError("Conflicting evidence for the same gene pair")
            both = list(candidates)
        for j in (0, 1):
            if len({p[j] for p in both}) != len(both):
                raise ValueError("Conflicting one-to-one assignments")
        ids = [graph.find(a) for a, b in both]
        status = "reciprocal" if member_keys is None else "sql_verified"
        counts.append(dict(left=left, right=right, reported=len(candidates), **{status: len(ids)},
                           components=len(set(ids)), retained_pairs=sum(k not in seen for k in ids),
                           outside_panels=len(set(ids)-seen), outside_nine_species=len(set(ids)-old)))
    return counts, len(prior - graph.parent.keys())


def run(base, root, out, *, members=None, catalog=None):
    files, hashes = sources(base, root)
    prior = history(base)
    sql, receipts = None, {}
    if (members is None) != (catalog is None):
        raise ValueError("Specify both SQL and catalog directories")
    if members is not None:
        from liver_members import load
        sql, receipts = load(members, root, catalog)
    rows, unresolved = summarize(edges(files), prior, sql)
    if sql is None and any(not r["reciprocal"] and r["reported"] for r in rows):
        raise ValueError("No matching reverse rows. Verify SQL members before counting families.")
    if unresolved:
        raise ValueError("Unresolved historical IDs")
    if any(not r["reported"] for r in rows):
        raise ValueError("Missing species pair")
    out.mkdir()
    save(out, rows, prior_genes=len(prior), unresolved=unresolved, inputs=hashes, old=OLD, panels=PANELS, sql=receipts,
         note="Protein graph screen only. No promoters, donor, sequence, or pretraining clearance.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--members", type=Path)
    p.add_argument("--catalog", type=Path)
    run(**vars(p.parse_args()))
