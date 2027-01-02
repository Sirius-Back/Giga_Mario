"""Verify the frozen dog/cat group ledger from full sequences, without using the original graph code."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(folder, name, key):
    path = Path(folder) / name
    m = json.loads((path.parent / "manifest.json").read_bytes())
    assert digest(path) == m[key]
    with path.open() as f:
        yield from csv.DictReader(f, delimiter="\t")


def members(labels):
    parts = defaultdict(set)
    for i, key in enumerate(labels):
        parts[key].add(i)
    return {frozenset(s) for s in parts.values()}


def load_sequences(rows, side, species, hashes):
    pending = defaultdict(list)
    for i, row in enumerate(rows):
        pending[row[side]].append((int(row[side + "_start"]), i))
    path, = (Path("refs1728") / species).glob("*.dna.toplevel.fa.gz")
    assert digest(path) == hashes[path.name]
    data = {}
    with gzip.open(path, "rb") as f:
        name = None
        seq = bytearray()
        for line in f:
            if line.startswith(b">"):
                if name in pending:
                    for x, i in pending.pop(name):
                        data[i] = bytes(seq[x:x+300]).upper()
                name = line[1:].split(None, 1)[0].decode()
                seq = bytearray()
            elif name in pending:
                seq.extend(line.strip())
        if name in pending:
            for x, i in pending.pop(name):
                data[i] = bytes(seq[x:x+300]).upper()
    assert not pending and len(data) == len(rows)
    assert all(len(s) == 300 and not s.strip(b"ACGT") for s in data.values())
    return data


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ledger = Path("groups1738/groups.tsv")
    assert digest(ledger) == "c72300423cd7626fc5a3a3c77d136c70896d7122163a30d23df3ee8c9b78daa8"
    rows = list(records("groups1738", "groups.tsv", "ledger"))
    it = iter(rows)
    paired = records("paired1731", "positions.tsv", "positions")
    parents = records("parents1736", "parents.tsv", "ledger")
    for i, (q, p) in enumerate(zip(paired, parents, strict=True)):
        if q["width"] == "300" and q["reciprocal"] == "1":
            r = next(it)
            assert int(r["row"]) == i == int(p["row"])
            assert r["parent"] == p["parent"] and p["coherent"] == "1"
            assert all(q[k] == r[k] for k in ("dog", "cat", "dog_start", "cat_start", "band", "matches", "reverse"))
    assert next(it, None) is None and len(rows) == 50414
    for side in ("dog", "cat"):
        starts = sorted((r[side], int(r[side + "_start"])) for r in rows)
        assert all(c != d or y - x >= 300 for (c, x), (d, y) in zip(starts, starts[1:]))
    placement = {}
    for r in rows:
        assert placement.setdefault(r["placement"], r["parent"]) == r["parent"]
    hashes = json.loads(Path("axes1728/manifest.json").read_bytes())["reference_hashes"]
    dog = load_sequences(rows, "dog", "canis_lupus_familiaris", hashes)
    cat = load_sequences(rows, "cat", "felis_catus", hashes)
    adj = {r["parent"]: set() for r in rows}
    translate = bytes.maketrans(b"ACGT", b"TGCA")
    # Keep words literally as first observed. Search both orientations on every lookup.
    owner = {}
    for i, r in enumerate(rows):
        other = cat[i].translate(translate)[::-1] if r["reverse"] == "1" else cat[i]
        assert int(r["matches"]) == sum(x == y for x, y in zip(dog[i], other))
        parent = r["parent"]
        for seq in (dog[i], cat[i]):
            rc = seq.translate(translate)[::-1]
            for j in range(260):
                word = seq[j:j+41]
                prev = owner.get(word) or owner.get(rc[259-j:300-j])
                if prev is None:
                    owner[word] = parent
                elif prev != parent:
                    adj[prev].add(parent)
                    adj[parent].add(prev)
    labels = {}
    for a in adj:
        if a in labels:
            continue
        queue = [a]
        while queue:
            node = queue.pop()
            if node not in labels:
                labels[node] = a
                queue.extend(adj[node])
    expected = dict(interval=list(range(len(rows))), chain=[r["parent"] for r in rows],
                    word41=[labels[r["parent"]] for r in rows])
    expected["alignment"] = expected["chain"]
    for k, ids in expected.items():
        assert members(ids) == members(r[k] for r in rows)
        assert all(r[k + "_ok"] == "1" for r in rows)
    stats = list(records("groups1738", "scores.tsv", "scores_sha256"))
    assert len({(r["stage"], r["band"]) for r in stats}) == len(stats) == 16
    for rec in stats:
        ids = expected[rec["stage"]]
        counts = Counter(t for t, r in zip(ids, rows) if rec["band"] in ("all", r["band"]))
        assert [int(rec[k]) for k in ("pairs", "components", "retained", "groups", "largest", "singletons")] == [
            counts.total(), len(counts), counts.total(), len(counts), max(counts.values(), default=0),
            sum(n == 1 for n in counts.values())]
    print(json.dumps(dict(pairs=len(rows), parents=len(adj), components=len(set(labels.values())),
                          words=len(owner), cells=len(stats), ledger=digest(ledger)), sort_keys=True))


if __name__ == "__main__":
    main()
