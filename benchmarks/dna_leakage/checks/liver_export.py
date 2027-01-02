"""Independent audit of export direction and provisional components, no assay reads."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import csv
import hashlib
import json
import sys


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(base, run):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    prior = run/"edges1740"
    m = json.loads((prior/"manifest.json").read_bytes())
    assert m["commit"].startswith("9e4ead6") and sha(prior/"scores.tsv") == m["scores_sha256"]
    with (prior/"scores.tsv").open() as f:
        counts = {(q["left"], q["right"]): int(q["reported"]) for q in csv.DictReader(f, delimiter="\t")}
    new = {sp for pair in counts for sp in pair}
    tables = {sp: run/"hom1740"/(sp+".tsv") for sp in new}
    for path in ("03/ensembl113", "04/outgroups", "05/vertebrates"):
        for t in (base/("20261228_v"+path)).glob("*.Compara.113.protein_default.homologies.tsv"):
            tables[t.name.split(".")[0]] = t
    assert len(new) == 3 and len(tables) == 12 and set(tables) == new | set(m["old"])
    links = defaultdict(set)
    by_direction = Counter()
    high = defaultdict(dict)
    for sp, t in tables.items():
        assert sha(t) == (m["inputs"][t.name] if sp in new else m["old"][sp])
        with t.open("rb") as f:
            assert next(f).startswith(b"gene_stable_id\t")
            keep = {s.encode() for s in tables}
            for line in f:
                r = line.rstrip(b"\n").split(b"\t")
                if r[7] not in keep:
                    continue
                a, b = (sp, r[0].decode()), (r[7].decode(), r[5].decode())
                assert a[0] == r[2].decode()
                links[a].add(b)
                links[b].add(a)
                if sp not in new or b[0] not in new or sp == b[0]:
                    continue
                by_direction[sp, b[0]] += 1
                if r[4] == b"ortholog_one2one" and r[13] == b"1":
                    key = tuple(sorted((sp, b[0])))
                    endpoints = tuple(sorted(((a, r[1]), (b, r[6]))))
                    identifier = int(r[14])
                    assert identifier not in high[key]
                    high[key][identifier] = (endpoints, sp)
    seen = set()
    for part, h in m["panels"].items():
        path = base/("20261228_v"+part)/"scores.tsv"
        assert sha(path) == h
        with path.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                species = {"human": "homo_sapiens", "mouse": "mus_musculus"}.get(r["species"], r["species"])
                seen.add((species, r["gene"].split(".")[0]))
    assert len(seen) == m["prior_genes"] == 19710 and seen <= links.keys()
    label = {}
    for start in links:
        if start in label:
            continue
        queue = [start]
        label[start] = start
        while queue:
            node = queue.pop()
            for neighbor in links[node]:
                if neighbor not in label:
                    queue.append(neighbor)
                    label[neighbor] = start
    past = {label[t] for t in seen}
    old = {label[t] for t in links if t[0] not in new}
    assert past <= old
    output = []
    for a, b in combinations(sorted(new), 2):
        pairs = list(high[a, b].values())
        assert len(pairs) == counts[a, b] == len({p[0][0] for p, _ in pairs}) == len({p[1][0] for p, _ in pairs})
        ids = [label[p[0][0]] for p, _ in pairs]
        output.append(dict(left=a, right=b, forward=by_direction[a, b], reverse=by_direction[b, a],
                           high_forward=sum(source == a for _, source in pairs),
                           high_reverse=sum(source == b for _, source in pairs),
                           provisional_components=len(set(ids)), outside_pairs=sum(i not in past for i in ids),
                           outside_panels=len(set(ids)-past), outside_nine=len(set(ids)-old)))
    return output


if __name__ == "__main__":
    rows = audit(Path(sys.argv[1]), Path(sys.argv[2]))
    w = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
