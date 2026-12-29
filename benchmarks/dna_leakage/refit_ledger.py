"""Cross-check paired S68 refits without selecting or pooling any performance estimates."""
import argparse
from itertools import product
from pathlib import Path

from intervention import verified
from nt_transfer import BATCH, EPOCHS, FILTERS, INITIAL, NT, allocation
from nt_transfer_audit import ASSAYS, TISSUES, read
from profile_panel import sha
from quantitative_contrasts import cell_data
from quantitative_grid import ARCHS, ARMS, GROUPS, SOURCES, locked, panel, plan
from zsv import save

SLOTS=range(20,40)


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def complete(rows,fields,expected):
    keys=[tuple(r[k] for k in fields) for r in rows]
    require(len(keys)==len(set(keys)) and set(keys)==set(expected),"Repeated or incomplete panel")


def linked(path,digest,n):
    require(sha(path)==digest,"Unlinked aggregate file")
    data=read(path)
    require(len(data)==n,"Incomplete aggregate file")
    return data


def allocation_rows(rows,tags):
    for r in rows:
        key=r["source"],r["method"]
        require(key in tags and all(r[k]==str(v) for k,v in tags[key].items()),
                "Changed role, draw or multiplicity")


def nt_slot(folder,slot,tags,reference):
    audit,paired=verified(folder/"audit")
    extra,shared=verified(folder/"common")
    origins,seed=allocation(slot)
    require(audit["slot"]==extra["slot"]==slot and extra["source"]==audit["scores_sha256"],
            "Mismatched NT common stopping")
    fields=("source","origin","tune","assay","stage","tissue")
    for data,stages,tissues in ((paired,("selected","last"),("macro",*TISSUES)),
                                (shared,("common",),("macro",))):
        complete(data,fields,product(SOURCES,origins,("0","1"),ASSAYS,stages,tissues))
    spec=dict(assignment_source=reference,graph=GROUPS,batch=BATCH,epochs=EPOCHS,encoder=NT,slot=slot)
    for sp in SOURCES:
        m,rows=verified(folder/("transfer_"+sp))
        require(all(d[k]==v for k,v in spec.items() for d in (audit,m)) and
                m["head_seed"]==seed and m["encoder_seed"]==INITIAL and m["source"]==sp and
                m["scores_sha256"]==audit["inputs"][sp] and len(rows)==32,"Unpaired NT training")
        allocation_rows(rows,tags)
    files=audit["files"]
    resources=linked(folder/"audit/resources.tsv",files["resources.tsv"],24)
    require(all(int(r["updates"])==440 for r in resources),"Wrong NT update budget")
    paths={f"transfer_{sp}/{origin}_{arm}_{mode}_{tune}"
           for sp,origin,arm,mode,tune in product(SOURCES,origins,FILTERS,(*ASSAYS,"shared"),(0,1))}
    require(paths=={f"transfer_{r['source']}/{r['fit']}" for r in resources}==set(extra["histories"]),
            "Missing fit")
    for name in paths:
        require(sha(folder/name/"history.tsv")==extra["histories"][name],"Changed NT history")
    fields=("source","origin","tune","assay","stage","tissue","method","mode")
    for file,n,stages,tissues in (("macro.tsv",64,("selected","last"),("macro",)),
                                  ("tissues.tsv",256,("selected","last"),TISSUES),
                                  ("common",32,("common",),("macro",))):
        if file=="common":
            rows=linked(folder/"common/macro.tsv",extra["macro"],n)
            require(all(int(r["slot"])==slot and int(r["seed"])==seed for r in rows),"Changed NT seed")
        else:
            rows=linked(folder/"audit"/file,files[file],n)
            allocation_rows(rows,tags)
        expected=[(*k,mode) for k in product(SOURCES,origins,("0","1"),ASSAYS,stages,tissues,FILTERS)
                  for mode in (k[3],"shared")]
        complete(rows,fields,expected)
    return dict(nt=audit["scores_sha256"],nt_common=extra["scores_sha256"],
                start_encoder=audit["starts"]["pretrained"],start_head=audit["starts"]["head"])


def quantitative_slot(folder,slot,plans,ends,digest,reference):
    replays={}
    for tag,q in plans:
        for arch in ARCHS:
            name="_".join((tag["source"],tag["method"],arch))
            _,m=cell_data(folder,tag,q,arch,ends,digest,reference)
            replays[name]=m["scores_sha256"]
    result={}
    for stage,total,n,full,models in (("contrasts",5440,2560,1024,16),("common",800,640,256,8)):
        p=folder/stage
        m,scores=verified(p)
        require(m["targets"]==digest and m["assignment_source"]==reference and
                m["slot"]==slot and m["graph"]==GROUPS,"Changed quantitative inputs")
        if stage=="common":
            require(m["primary"]==result["contrasts"],"Unpaired quantitative common epoch")
        expected=set(product(SOURCES,FILTERS if stage=="common" else ARMS,ARCHS))
        keys={"_".join(v) for v in expected}
        require(len(keys)==models and keys==set(m["replays"]) and all(replays[k]==v for k,v in m["replays"].items()),
                "Wrong quantitative replay digest")
        obs=linked(p/"observed.tsv",m["observed"],n)
        require(sum(r["stratum"]=="all" for r in obs)==full and len(scores)==total,
                "Incomplete quantitative panel")
        lookup={(r["source"],r["method"]):r["assignment"] for r,_ in plans}
        for data in (obs,scores):
            require(all(int(r["slot"])==slot for r in data),"Mixed refit slots")
        fields=("source","assay","tissue","endpoint","stage","stratum","arch","mode","method")
        for data,labels in ((obs,fields),(scores,fields+("axis","first","second"))):
            require(len({tuple(r[k] for k in labels) for r in data})==len(data),"Duplicate output")
        require({(r["source"],r["method"],r["arch"]) for r in obs}==expected and
                all(r["assignment"]==lookup[r["source"],r["method"]] for r in obs),
                "Unpaired quantitative assignments")
        result[stage]=m["scores_sha256"]
    return result


def verify_series(records):
    complete(records,("slot","source","method"),product(SLOTS,SOURCES,ARMS))
    require(len({r["start_encoder"] for r in records})==1,"Encoder changed")
    for key in ("seed","start_head","nt","nt_common","contrasts","common"):
        unique={r[key] for r in records}
        require(len(unique)==len(SLOTS) and len({(r["slot"],r[key]) for r in records})==len(SLOTS),
                "Repeated or inconsistent refit "+key)


def run(root,mapping,reference,targets,nt,quantitative,out):
    if out.exists():
        raise FileExistsError(out)
    cohort=locked(root,mapping,reference)
    (_,_,ends),digest=panel(targets)
    records=[]
    for slot in SLOTS:
        plans=plan(cohort,slot)
        tags={(r["source"],r["method"]):r for r,_ in plans if r["method"] in FILTERS}
        name=f"slot_{slot}"
        info=nt_slot(nt/name,slot,tags,cohort[-1])
        values=quantitative_slot(quantitative/name,slot,plans,ends,digest,cohort[-1])
        records.extend(dict(tag,shared_assignment=int(tag["method"] in FILTERS),**info,**values)
                       for tag,_ in plans)
    verify_series(records)
    out.mkdir()
    save(out,records,assignment_source=cohort[-1],targets=digest,graph=GROUPS,
         note="Only family and 7/25 share roles across endpoints. Different objectives and update budgets.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","mapping","reference","targets","nt","quantitative","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
