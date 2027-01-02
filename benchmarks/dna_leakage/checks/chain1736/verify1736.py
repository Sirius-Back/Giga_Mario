"""Read the independent C++ reconstruction from stdin. Never export coordinates."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import sys


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    m=json.loads((path/"manifest.json").read_bytes())
    assert sha(path/"scores.tsv")==m["scores_sha256"]
    return m


def audit(stream):
    p=Path("parents1736")
    q=Path("paired1731")
    m=read(p)
    z=read(q)
    assert m["commit"].startswith("88531ca") and m["paired"]==z["scores_sha256"]
    assert m["checks"]["blocks.tsv"]==sha(Path("chain1736/blocks.tsv"))
    assert m["ledger"]==sha(p/"parents.tsv") and z["positions"]==sha(q/"positions.tsv")
    parent_flags={}
    bad=set()
    counts=defaultdict(Counter)
    blocks=defaultdict(set)
    n=0
    with (p/"parents.tsv").open() as a,(q/"positions.tsv").open() as b:
        for i,(r,t) in enumerate(zip(csv.DictReader(a,delimiter="\t"),csv.DictReader(b,delimiter="\t"),strict=True)):
            fields=next(stream).split()
            assert fields[0]=="W" and fields[1]==str(i)==r["row"]
            assert fields[2:5]==[r["block"],r["parent"],r["width"]]
            assert fields[5:]==[t[k] for k in ("dog","dog_start","cat","cat_start","reverse","matches")]
            ratio=int(t["matches"])/int(t["width"])
            band="ge80" if ratio>=.8 else ("70to80" if ratio>=.7 else "lt70")
            assert r["band"]==t["band"]==band and r["width"]==t["width"]
            assert r["coherent"] in ("0","1") and parent_flags.setdefault(r["parent"],r["coherent"])==r["coherent"]
            for stage in ("spans","intergenic","unique_maf","reciprocal"):
                if stage!="spans":
                    assert r[stage]==t[stage] and r[stage] in ("0","1")
                    if r[stage]=="0":continue
                for level in (band,"all"):
                    key=(r["width"],level,stage)
                    counts[key][r["parent"]]+=1
                    blocks[key].add(r["block"])
            n+=1
    for line in stream:
        fields=line.split()
        if fields[0]=="END":break
        assert fields[0]=="X" and fields[1] not in bad
        bad.add(fields[1])
    else:raise ValueError("Missing completion marker")
    assert list(map(int,fields[1:]))==[m["blocks"],m["parents"],m["invalid"],n,597]
    assert len(bad)==m["invalid"] and m["blocks"]==2231328 and n==258453
    assert next(stream,None) is None
    assert all(int(v)==int(k not in bad) for k,v in parent_flags.items())
    with (p/"scores.tsv").open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    keys={(r["width"],r["band"],r["stage"]) for r in rows}
    assert len(keys)==len(rows)==48 and set(counts)<=keys
    for r in rows:
        k=(r["width"],r["band"],r["stage"])
        c=counts[k]
        resolved=[amount for k0,amount in c.items() if k0 not in bad]
        assert [int(r[name]) for name in ("windows","blocks","unresolved","chains","largest")]==[
            sum(c.values()),len(blocks[k]),sum(c.values())-sum(resolved),len(resolved),max(resolved,default=0)]
    print(json.dumps(dict(blocks=m["blocks"],parents=m["parents"],invalid=len(bad),windows=n,
                          scores_sha256=m["scores_sha256"],ledger=m["ledger"],cells=len(keys)),sort_keys=True))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run checks without -O")
    audit(sys.stdin)
