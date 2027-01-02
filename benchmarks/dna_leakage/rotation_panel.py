"""Lock quantitative coverage before fitting the historical promoter rotations."""
import argparse
from pathlib import Path

import numpy as np

from external_fit import ROLES
from fixed_queries import ARMS, INITIAL, ORDER, expected_order
from intervention import verified
from profile_panel import CHANNELS, roster
from quantitative_fit import BATCH, EPOCHS, membership
from quantitative_grid import check_windows, locked, panel
from refit_ledger import require
from role_resampling import fingerprint
from rotation_mlp import plans
from zsv import save

TARGET = "fc9819aa995ccd69dae06f176ddfa050d0a0bdeaabd177a709f2be4573b173e3"
REGISTRY = "f99c2f2e27ff3ac0d0b23d0fe5d2ecf22a3c12b8cb47748716d5f84f7a879738"
FILTERS = "4913e39984c8c2cd7318324fd616e2378d2743a03f952d5fcecb08adbeddfc3a"
FILES = {"train":"c373378976a5708c381ca9047a2ed2dc4403644e0fb886035fa995c3c20ca311",
         "visible":"31c94e1579dadc80de70736257904d4cb73a63581bed90487459a4f6bdc033e8"}


def coverage(counts):
    """No exclusion of low-depth windows or empty profiles from level assessment."""
    n=np.asarray(counts)
    require(n.ndim==1 and n.size and n.dtype.kind in "iu" and n.min()>=0,"Invalid counts")
    return dict(n=len(n),empty=int(sum(n==0)),low=int(sum((n>0)&(n<10))),
                middle=int(sum((n>=10)&(n<20))),high=int(sum(n>=20)))


def check_roles(rows,q,source):
    ids,_=membership(q,len(rows))
    require(len(ids)==1543 and [len(q[k]) for k in ROLES]==[550,150,281,281,281],
            "Unexpected quantitative split")
    check_windows(rows,q)
    for k in ROLES:
        species=source if k in ROLES[:2] else {"human":"mouse","mouse":"human"}[source]
        require(all(rows[i]["species"]==species for i in q[k]),"Different species in role")


def prepare(root,mapping,reference,history,rotation,filters,targets):
    cohort=locked(root,mapping,reference)
    grid,digest=plans(cohort,history,rotation,filters)
    f,_=verified(filters)
    require(digest==FILTERS and all(f[k]==v for k,v in FILES.items()),"Different filtering run")
    cells=[r for r in grid if r[2] in ARMS]
    require(len(cells)==12 and len({r[:3] for r in cells})==12,"Missing rotation")
    for sp,_,_,q,_ in cells:
        check_roles(cohort[0],q,sp)
    outcomes,target=panel(targets)
    meta,_=verified(targets)
    require(target==TARGET and meta["scores_sha256"]==REGISTRY,"Different quantitative panel")
    return cohort[0],cells,outcomes


def describe(cells,ends):
    libs={}
    for r in roster():
        key=r["species"],r["assay"]+"_"+r["tissue"]
        libs.setdefault(key,[]).append(r)
    for sp,t,arm,q,kin in cells:
        for role in ROLES:
            species=sp if role in ROLES[:2] else {"human":"mouse","mouse":"human"}[sp]
            ids=q[role]
            for j,c in enumerate(CHANNELS):
                records=libs[species,c]
                yield dict(source=sp,rotation=t,method=arm,role=role,species=species,
                           channel=c,order=fingerprint(ids),libraries=len(records),
                           flagged=sum(r["qc"]!="none" for r in records),
                           kin=kin.get(role+"_kin",""),**coverage(ends[ids,j]))


def protocol():
    return dict(targets=TARGET,registry=REGISTRY,filters=FILTERS,files=FILES,
                epochs=EPOCHS,batch=BATCH,batch_seed=ORDER,initial=list(INITIAL),
                train_order=expected_order(),internal=True)


def run(out,**paths):
    _,cells,targets=prepare(**paths)
    results=list(describe(cells,targets[2]))
    require(len(results)==480,"Incomplete coverage report")
    out.mkdir()
    save(out,results,**protocol())


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","mapping","reference","history","rotation","filters","targets","out"):
        p.add_argument("--"+key,type=Path,required=True)
    return p


if __name__=="__main__":
    run(**vars(parser().parse_args()))
