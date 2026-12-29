"""Trace external links to the old supervised panel, then mask complete affected blocks."""
from argparse import ArgumentParser
from collections import defaultdict, deque
from pathlib import Path

from independent_pairs import connect, history, join, write
from windows import Components


class Trace(Components):
    def __init__(self):
        super().__init__([])
        self.neighbours = defaultdict(set)

    def link(self, a, b):
        super().link(a, b)
        if a != b:
            self.neighbours[a].add(b)
            self.neighbours[b].add(a)

    def path(self, start, goals, stable=False):
        queue = deque([start])
        parent = {start: None}
        while queue:
            node = queue.popleft()
            if node in goals:
                path = []
                while node is not None:
                    path.append(node)
                    node = parent[node]
                return list(reversed(path))
            for k in sorted(self.neighbours[node]):
                if k in parent or (stable and k.startswith(("mouse:", "human:"))):
                    continue
                parent[k] = node
                queue.append(k)
        return []


def trace_rows(uf, base, external):
    origin = {"e:"+r["gene"] for r in base}
    roots = {uf.find(k) for k in origin}
    direct = {i for i, r in enumerate(external) if uf.find("e:"+r["gene"]) in roots}
    records = base+external
    for r in records:
        join(uf, "e:"+r["gene"], "block:"+r["block"])
    groups = [uf.find("e:"+r["gene"]) for r in records]
    first = len(base)
    previous = set(groups[:first])
    links = []
    for i, r in enumerate(external, first):
        if groups[i] not in previous:
            continue
        key = "e:"+r["gene"]
        path = uf.path(key, origin)
        stable = uf.path(key, origin, True)
        if not path:
            raise ValueError("Missing connection")
        linked = [j for j in range(first) if groups[i] == groups[j]]
        links.append(dict(index=i, species=r["species"], symbol=r["symbol"],
                          prior_block=int(i-first in direct), old_indices=",".join(map(str,linked)),
                          old_roles=",".join(sorted({base[j]["role"] for j in linked})),
                          path=" ".join(path), stable_path=" ".join(stable)))
    return links, groups


def trace(ncbi, mgi, inventory, candidates, tissue, base, external, out):
    uf = Trace()
    *_, old = connect(ncbi, mgi, inventory, candidates, tissue, base, external, trace=uf)
    fields = ("species","gene","block","symbol","role")
    a, b = history(base, fields), history(external, fields[:-1])
    links, groups = trace_rows(uf, a, b)
    if sum(r["prior_block"] for r in links) != sum(r["development"] for r in old):
        raise ValueError("Identity linkage mismatch")
    out.mkdir()
    print("path digest", write(out/"links.tsv", links))
    print("group digest", write(out/"groups.tsv", [
        dict(index=i, gene=r["gene"], group=groups[i]) for i,r in enumerate(a+b)]))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("ncbi", "mgi", "inventory", "candidates", "tissue", "base", "external", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    trace(**vars(p.parse_args()))
