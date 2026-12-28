"""Mixed-test homology strata and within-query comparison across source orders."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from external_fit import EXTERNAL,COHORT
from frozen_tissue import load,source_order
from tissue_data import ASSAYS,TISSUES
from intervention import verified
from zsv import save

HITS={"human":"ede366165c75b74b255ddc75df55a07c0fe0c67859e4423df7aba8df9ba7f538",
      "mouse":"9ad2f0712a8078be8eb87ac978d4e6ded320ece75122277322dda0addc1f6e71"}


def matrix(root,sp,g,rows):
    path=root.parent/"20261228_v07"/sp
    seed=verified(path)[0]["seed"]
    path=path/"blast"
    ids=np.random.default_rng(seed+10).permutation(np.concatenate([g[k] for k in ("pool","val","test")]))
    expected="".join(f">s{i}\n{rows[j]['dna']}\n" for i,j in enumerate(ids))
    if (path/"panel.fa").read_text()!=expected or hashlib.sha256((path/"hits.tsv").read_bytes()).hexdigest()!=HITS[sp]:
        raise ValueError("Candidate order or digest")
    scores=np.full((425,len(rows)),-1,dtype=np.int16)
    pos={v:i for i,v in enumerate(g["test"])}
    with (path/"hits.tsv").open() as f:
        for line in f:
            a,b,z=line.split()
            i,j=[ids[int(x.removesuffix("_Reversed")[1:])] for x in (a,b)]
            for u,v in ((i,j),(j,i)):
                if u in pos:
                    k=pos[u]
                    scores[k,v]=max(scores[k,v],int(z))
    return scores


def contrast(loss,exposure,external,reps=10000):
    # Rows are test promoters. Columns are shared random source orders.
    if loss.shape!=exposure.shape or loss.shape[1]!=len(external):
        raise ValueError("Unpaired losses")
    n=exposure.sum(1)
    eligible=(n>0)&(n<len(external))
    if not eligible.any():
        raise ValueError("No crossover")
    e=exposure[eligible].astype(float)
    l=loss[eligible]
    z=np.broadcast_to(external,l.shape)
    rng=np.random.default_rng(1577)
    def calc(w):
        rel=e@w
        other=(1-e)@w
        def diff(y):
            return ((1-e)*y)@w/other-(e*y)@w/rel
        return diff(l),diff(l-z)
    raw,adj=calc(np.ones((len(external),1)))
    draws=[]
    for i in range(0,reps,100):
        size=min(100,reps-i)
        # Positive weights avoid losing a query whose relative occurs only once.
        w=rng.exponential(size=(len(external),size))
        f=rng.exponential(size=(len(e),size))
        r,d=calc(w)
        draws.extend(np.stack([(f*v).sum(0)/f.sum(0) for v in (r,d)],axis=1))
    lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
    return dict(crossover=int(eligible.sum()),raw=raw.mean(),raw_lo=lo[0],raw_hi=hi[0],
                adjusted=adj.mean(),adj_lo=lo[1],adj_hi=hi[1])


def run(root,out):
    base,records=verified(root/"tissue_mlp")
    rows,groups=load(root)
    if base["cohort"]!=COHORT or base["external"]!=EXTERNAL:
        raise ValueError("Membership")
    result=[]
    for sp,g in groups.items():
        scores=matrix(root,sp,g,rows)
        related=[]
        similarity=[]
        predictions={a:[] for a in ASSAYS}
        for seed in range(155400,155420):
            with np.load(root/"tissue_mlp"/f"{sp}_{seed}_naive_shared"/"predictions.npz") as p:
                tr=p["ids"][p["train"]]
                te=p["ids"][p["test"]]
                np.testing.assert_array_equal(te,g["test"])
                np.testing.assert_array_equal(tr,dict(source_order(g,seed))["naive"])
                parents={rows[j]["block"] for j in tr}
                related.append([rows[i]["block"] in parents for i in te])
                similarity.append(scores[:,tr].max(1))
                for a in ASSAYS:
                    obs=np.array([[float(rows[i][a+"_"+t]) for t in TISSUES] for i in te])
                    predictions[a].append(np.square(obs-p[a+"_selected"][p["test"]]).mean(1))
        sim=np.array(similarity).T
        kin=np.array(related).T
        for a in ASSAYS:
            sub=[r for r in records if r["source"]==sp and r["assay"]==a and r["method"]=="naive"
                 and r["mode"]=="shared" and r["stage"]=="selected"]
            assert [int(r["allocation"]) for r in sub]==list(range(155400,155420))
            loss=np.array(predictions[a]).T
            np.testing.assert_allclose(loss.mean(0),[float(r["test"]) for r in sub])
            np.testing.assert_array_equal(kin.sum(0),[int(r["test_kin"]) for r in sub])
            info=contrast(loss,kin,np.asarray([float(r["zsv"]) for r in sub]))
            strata={"no_candidate":sim<0,"below25":(sim>=0)&(sim<25),"25to59":(sim>=25)&(sim<60),"60plus":sim>=60}
            assert sum(int(x.sum()) for x in strata.values())==loss.size
            for k,mask in dict(strata,kin=kin,no_kin=~kin).items():
                result.append(dict(source=sp,assay=a,stratum=k,queries=int(mask.any(1).sum()),
                                   observations=int(mask.sum()),test=loss[mask].mean() if mask.any() else "",
                                   passes=sum(int(r["pass_skill"]) for r in sub),**info))
    out.mkdir()
    save(out,result,cohort=COHORT,external=EXTERNAL,hits=HITS,base=base["scores_sha256"],
         anchor="unfiltered shared network across 20 orders, absent loss minus present loss",
         uncertainty="10000 crossed exponential-weight draws, test components x orders conditional on external cohort")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
