"""Recount dog/cat selection using server-only coordinates or verify exported summaries."""
import argparse, csv, hashlib, json
from pathlib import Path
from collections import Counter

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    m=json.loads((path/"manifest.json").read_bytes())
    assert sha(path/"scores.tsv")==m["scores_sha256"]
    with (path/"scores.tsv").open() as f:
        return m,list(csv.DictReader(f,delimiter="\t"))

def recount(directory,meta,summary,axes,paired):
    path=directory/"positions.tsv"
    assert sha(path)==meta["positions"]
    stats=Counter()
    for i,r in enumerate(summary):
        for k in r:
            if k not in ("width","band"):stats[i,k]=0
    keys={(int(r["width"]),r["band"]):i for i,r in enumerate(summary)}
    with path.open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            n={k:int(v) for k,v in r.items() if k not in ("dog","cat","band")}
            w=n["width"]
            assert 0<=n["matches"]<=w and n["reverse"] in (0,1)
            frac=n["matches"]/w
            band="ge80" if frac>=.8 else ("70to80" if frac>=.7 else "lt70")
            assert r["band"]==band
            i=keys[w,band]
            for side in ("dog","cat"):
                assert 0<=n[side+"_start"]<=axes[side,r[side]]-w
                assert n[side+"_hits"]>=1 and n[side+"_clear"] in (0,1)
            clear=min(n["dog_clear"],n["cat_clear"])
            single=clear and n["dog_hits"]+n["cat_hits"]==2
            assert clear==n["intergenic"] and single==n["unique_maf"]
            if paired:
                agree,primary=n["agree"],n["primary"]
                cat,dog=n["cat_paf"],n["dog_paf"]
                assert 0<=primary<=agree<=min(cat,dog)
                assert single or agree==0
                assert n["contact"]==bool(single and cat)
                assert n["placed"]==bool(agree)
                assert n["reciprocal"]==bool(primary and cat+dog==2)
            n["spans"]=1
            for k in summary[i]:
                if k not in ("width","band"):stats[i,k]+=n[k]
    for (i,k),count in stats.items():assert count==int(summary[i][k]),(i,k,count)
    print("verified ledger",directory.name,meta["positions"])

def run(root,server,direct):
    a,inventory=read(root/"axes1728")
    scan,spans=read(root/"scan1726")
    assert a["scan"]==scan["scores_sha256"] and a["scores_sha256"]=="bae6b79682117648754f415505ac9bf377c01af7541be511e64611b3aaf8e764"
    axes={("dog" if r["species"]=="canis_lupus_familiaris" else "cat",r["chrom"]):int(r["bases"]) for r in inventory if int(r["autosome"])}
    assert len(axes)==56
    expected={int(r["width"]):int(r["spans"]) for r in spans if r["rule"]=="acgt"}
    f,original=read(root/"direct1731")
    assert f["axes"]==a["scores_sha256"] and f["buffer"]==5000
    assert f["archive"]=="1cfa58b7dffb0c32aebd0f380a3184fa3676f28a6ff3cb0576e01a6f4aa2c4dd"
    for j in range(1 if direct else 2):
        folder=root/("paired1731" if j else "direct1731")
        m,rows=read(folder)
        assert m["commit"]=="ed67967f5666944ddd622f9af3c73f913971a7a3"
        if j:
            b,_=read(root/"reverse1730")
            assert b["axes"]==f["axes"] and m["forward"]==f["scores_sha256"] and m["back"]==b["scores_sha256"]
        assert len(rows)==9 and {(int(r["width"]),r["band"]) for r in rows}=={(w,k) for w in expected for k in ["lt70","70to80","ge80"]}
        for q,r in zip(original,rows,strict=True):
            for k in ["width","band","spans","intergenic","unique_maf"]:assert q[k]==r[k]
            assert min(int(q[k]) for k in ["dog_clear","cat_clear"])>=int(q["intergenic"])
            assert max(int(q[k]) for k in ["dog_clear","cat_clear"])<=int(q["spans"])
            stages=["spans","intergenic","unique_maf"]+(["contact","placed","reciprocal"] if j else [])
            vals=[int(r[k]) for k in stages]
            assert vals==sorted(vals,reverse=True) and min(vals)>=0
        for w,count in expected.items():
            totals=[sum(int(r[k]) for r in rows if int(r["width"])==w) for k in stages]
            assert totals[0]==count
            print(folder.name,w,dict(zip(stages,totals)))
        if server:recount(folder,m,rows,axes,j)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--server",action="store_true")
    p.add_argument("--direct",action="store_true")
    opt=p.parse_args()
    run(Path.cwd() if opt.server else Path(__file__).parent,opt.server,opt.direct)
