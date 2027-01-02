"""Exploratory one-relative replacement on the previously scored 0.8 test queries."""
import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from external_fit import dataset,design,fit,select,kin,COHORT,EXTERNAL,MODES
from zsv import save


def pair(eligible,relative,gc,index):
    if relative in eligible or len(set(eligible))!=len(eligible) or len(eligible)<550:
        raise ValueError("Invalid replacement pool")
    order=np.random.default_rng([1578,index]).permutation(eligible)
    # Choose the closest GC count before sampling the common base.
    j=np.argmin(abs(gc[order]-gc[relative]))
    common=np.delete(order,j)[:549]
    return np.append(common,order[j]),np.append(common,relative)


def plans(rows,groups,gc):
    for sp,g in groups.items():
        byblock={rows[j]["block"]:j for j in g["pool"]}
        if len(byblock)!=len(g["pool"]):
            raise ValueError("Repeated source component")
        for i,j in enumerate(g["test"]):
            block=rows[j]["block"]
            if block in byblock:
                r=byblock[block]
                yield sp,i,pair(g["family"],r,gc,int(j))


def draw(args):
    rows,groups,x,y,gc,model=STATE
    sp,i,trains=args
    results=[]
    for arm,tr in zip(("control","relative"),trains):
        q=design(rows,groups[sp],sp,tr)
        if [kin(rows,q,tr,k) for k in ("val","test","zsv")]!=[0,int(arm=="relative"),0]:
            raise ValueError("Unexpected kin")
        if (rows[tr[-1]]["block"]==rows[q["test"][i]]["block"])!=(arm=="relative"):
            raise ValueError("Incorrect focal pair")
        with TemporaryDirectory(prefix="dna_swap_") as folder:
            for mode in MODES:
                path=Path(folder)/mode
                fitted=list(fit(x,y,q,mode,15520,model=="tissue_mlp",path,boot=True))
                with np.load(path/"predictions.npz") as p:
                    np.testing.assert_array_equal(p["ids"][p["test"]],q["test"])
                    for rec in fitted:
                        a=rec["assay"]
                        pred=p[a+"_selected"][p["test"]].astype(float)
                        errors=np.square(pred-y[q["test"]][:,select(a)]).mean(1)
                        np.testing.assert_allclose(errors.mean(),rec["test"],atol=1e-10)
                        results.append(dict(source=sp,case=i,arm=arm,mode=mode,gc_bases=gc[tr[-1]],
                                            focal=errors[i],other=np.delete(errors,i).mean(),**rec))
    return results


def run(root,out,workers,model):
    import torch
    global STATE
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if model=="tissue_mlp":
        rows,groups,x,y=dataset(root,model)
    else:
        from external_extend import expanded
        rows,groups,x,y=expanded(root,model)
    gc=np.asarray([r["dna"].count("G")+r["dna"].count("C") for r in rows])
    STATE=rows,groups,x,y,gc,model
    schedule=list(plans(rows,groups,gc))
    count={sp:sum(u[0]==sp for u in schedule) for sp in groups}
    if not min(count.values()):
        raise ValueError("No replacement cases")
    print(count,flush=True)
    records=[]
    out.mkdir()
    with get_context("fork").Pool(workers) as pool:
        for i,result in enumerate(pool.imap(draw,schedule)):
            if len(result)!=8:
                raise ValueError("Incomplete swap")
            records.extend(result)
            if i%20==0:
                print(i,len(records),flush=True)
    save(out,records,external=EXTERNAL,cohort=COHORT,counts=count,seed=15520,workers=workers,
         role="fixed test, selected readouts, one source replacement per eligible query",
         candidates=425,model=model,match="nearest GC count in eligible pool. Common base resampled for each pair.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",choices=("tissue_mlp","nt_pre","cad"),default="tissue_mlp")
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
