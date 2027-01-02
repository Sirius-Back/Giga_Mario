"""Sequence-only splits on audited Compara pairs. Never use family IDs as features."""
import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from controls import macro_f1
from compara import locus
from quota import allocate_checked
from stress import hashfrag
from windows import Components
from zsv import integrity,metrics,save


def union(*maps):
    ids=set(maps[0])
    uf=Components(ids)
    for groups in maps:
        if set(groups)!=ids:
            raise ValueError("ID drift")
        first={}
        for i,g in groups.items():
            uf.link(i,first.setdefault(g,i))
    return {i:uf.find(i) for i in sorted(ids)}


def protein_graph(aa,dest):
    path=dest/"protein.fa"
    path.write_text("".join(f">p{i}\n{s}\n" for i,s in enumerate(aa)))
    hits=dest/"pairs.tsv"
    subprocess.run(["blastp","-query",str(path),"-subject",str(path),"-evalue","0.0001",
                    "-num_threads","2","-max_target_seqs",str(len(aa)),
                    "-outfmt","6 qseqid sseqid evalue","-out",str(hits)],check=True)
    uf=Components(range(len(aa)))
    for line in hits.read_text().splitlines():
        a,b,e=line.split()
        if float(e)<=.0001:
            uf.link(int(a[1:]),int(b[1:]))
    return {i:uf.find(i) for i in range(len(aa))}


def methods(seq,aa,oracle,dest,chromosomes,extra=False):
    yield "random",dict(enumerate(range(len(seq)))),0.
    controls={}
    for word,thresholds in ((7,(25,45)),(5,(15,20))):
        start=time.perf_counter()
        for name,g in hashfrag(dest/f"w{word}",seq,word,thresholds):
            controls[name]=g
            yield name,g,time.perf_counter()-start
    start=time.perf_counter()
    protein=protein_graph(aa,dest)
    yield "translation",protein,time.perf_counter()-start
    yield "combined",union(protein,controls["hf_w7_t25"]),time.perf_counter()-start
    if extra:
        yield "union5",union(protein,controls["hf_w5_t20"]),time.perf_counter()-start
        yield "union45",union(protein,controls["hf_w7_t45"]),time.perf_counter()-start
    yield "oracle",oracle,0.
    yield "chromosome",chromosomes,0.


def kernel(aa):
    from scipy.sparse import csr_matrix
    vocab={}
    indices=[]
    for s in aa:
        for j in range(len(s)-2):
            token=s[j:j+3]
            indices.append(vocab.setdefault(token,len(vocab)))
    x=csr_matrix((np.ones(len(indices)),indices,np.arange(0,len(indices)+1,len(aa[0])-2)),
                 shape=(len(aa),len(vocab)))
    x.sum_duplicates()
    g=(x@x.T).toarray()
    norms=np.sqrt(g.diagonal())
    return g/norms[:,None]/norms[None,:]


def predict(g,visible,truth,distal,tr):
    nn=tr[g[:,tr].argmax(1)]
    yield "aa_nn","family_code",truth[nn]
    gram=g[np.ix_(tr,tr)]
    coef=np.linalg.solve(gram+.05*np.eye(len(tr)),2.*truth[tr]-1.)
    yield "aa_ridge","family_code",(g[:,tr]@coef>0).astype(int)
    design=np.column_stack([np.ones(len(g)),visible])
    w=np.linalg.lstsq(design[tr],distal[tr],rcond=None)[0]
    yield "gc3_ols","distal_gc3",design@w
    offset=(distal[tr]-design[tr]@w)
    beta=np.linalg.solve(gram+.5*np.eye(len(tr)),offset)
    yield "gc3_ridge","distal_gc3",design@w+g[:,tr]@beta


def panel(rows,kind,idx,dest,extra_unions=False):
    from Bio.Seq import Seq
    dest.mkdir()
    extra=any(r["species"]=="danio_rerio" for r in rows)
    seed=(9310 if extra else 7310)+idx+(100 if kind=="paralog" else 0)
    rng,mask=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(2))
    rows=[rows[i] for i in rng.permutation(len(rows))]
    dna={i:r["dna"] for i,r in enumerate(rows)}
    family={i:r["family"] for i,r in enumerate(rows)}
    if set(Counter(family.values()).values())!={2}:
        raise ValueError("Expected pairs")
    held={i for i,r in enumerate(rows) if int(r["external"])}
    dev=sorted(set(dna)-held)
    aa=[str(Seq(s).translate()) for s in dna.values()]
    if aa!=[r["aa"] for r in rows] or any(len(s)!=100 for s in aa):
        raise ValueError("Translation changed")
    g=kernel(aa)
    visible=np.array([sum(b in "GC" for b in s[2::3])/100 for s in dna.values()])
    distal=np.array([float(r["gc3"]) for r in rows])
    codes={k:mask.integers(0,2,64) for k in sorted(set(family.values()))}
    truth=np.stack([codes[k] for k in family.values()])
    np.savez_compressed(dest/"truth.npz",gene=[r["gene"] for r in rows],code=truth,
                        gc3=distal,visible=visible)
    for method,groups,elapsed in methods([dna[i] for i in dev],[aa[i] for i in dev],
                                       {j:family[i] for j,i in enumerate(dev)},dest,
                                       {j:locus(rows[i])[0] for j,i in enumerate(dev)},extra or extra_unions):
        roles,info=allocate_checked(groups,seed)
        base=dict(kind=kind,panel=idx,seed=seed,method=method,**info,elapsed=elapsed)
        if not roles:
            yield base
            continue
        roles={dev[i]:r for i,r in roles.items()}|dict.fromkeys(held,"zsv")
        check=integrity(dna,family,roles)
        indices={r:np.array([i for i in dna if roles[i]==r]) for r in ("train","val","test","zsv")}
        base["null_mse"]=float(np.mean((distal[indices["zsv"]]-distal[indices["train"]].mean())**2))
        predictions={"roles":[roles[i] for i in dna],"group":[str(groups.get(j)) for j in range(len(dev))],
                     "dev":dev}
        for name,task,pred in predict(g,visible,truth,distal,indices["train"]):
            loss=task=="distal_gc3"
            scores={}
            for r,q in indices.items():
                scores[r]=float(np.mean((distal[q]-pred[q])**2)) if loss else macro_f1(truth[q],pred[q],2)
            predictions[name]=pred
            yield base|check|dict(model=name,task=task,metric="mse" if loss else "macro_f1",
                                 **metrics(**scores,loss=loss))
        np.savez_compressed(dest/f"{method}.npz",**predictions)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--extra-unions",action="store_true")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    path=args.source/"scores.tsv"
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if sha!=json.loads((args.source/"manifest.json").read_text())["scores_sha256"]:
        raise ValueError("Input digest")
    with path.open() as f:
        data=list(csv.DictReader(f,delimiter="\t"))
    results=[]
    for kind in ("ortholog","paralog"):
        for j in range(5):
            subset=[r for r in data if r["kind"]==kind and int(r["panel"])==j]
            results.extend(panel(subset,kind,j,args.out/f"{kind}_{j}",args.extra_unions))
            print(kind,j,len(results),flush=True)
    save(args.out,results,source_sha256=sha,hashfrag=version("hashFrag"),
         blastp=subprocess.check_output(["blastp","-version"],text=True).splitlines()[0])


if __name__=="__main__":
    main()
