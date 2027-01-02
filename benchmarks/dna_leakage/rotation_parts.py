"""Persist one complete search at a time and validate all six before release."""
import argparse
import csv
from importlib.metadata import version
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from intergenic_repeats import write
from intervention import verified
from profile_panel import sha
from quantitative_grid import GROUPS, locked
from refit_ledger import require
from rotation_filters import ARMS, evaluate, restore
from rotation_mlp import plans
from zsv import save


def publish(dest, data, spec, part):
    a,b,c=data
    dest.mkdir()
    save(dest,a,**spec,part=part,train=write(dest/"train.tsv",b),visible=write(dest/"visible.tsv",c))


def read_part(dest, spec, part, source, turn, n):
    info, scores=verified(dest)
    require(info["part"]==part and all(info[k]==v for k,v in spec.items()), "Different checkpoint")
    tables=[scores]
    for key in ("train","visible"):
        path=dest/(key+".tsv")
        require(sha(path)==info[key], "Corrupt search table")
        with path.open() as f:
            tables.append(list(csv.DictReader(f,delimiter="\t")))
    require([len(t) for t in tables]==[4,2200,n], "Incomplete checkpoint")
    require([r["method"] for r in scores]==list(ARMS), "Different methods")
    require(all(r["source"]==source and int(r["rotation"])==turn for t in tables for r in t),
            "Mixed search spaces")
    return tables


def run(root,mapping,reference,history,rotation,parts,out,part):
    require(version("hashFrag")=="1.0.2", "Unexpected hashFrag version")
    cohort=locked(root,mapping,reference)
    digest,cells=restore(cohort,history,rotation)
    code={name:sha(Path(__file__).with_name(name+".py")) for name in
          ("rotation_parts","rotation_filters","role_rotation","intergenic_hashfrag")}
    spec=dict(rotation=digest,graph=GROUPS,reference=cohort[-1],code=code,
              hashfrag=version("hashFrag"),blast=subprocess.check_output(
                  ["blastn","-version"],text=True).splitlines()[0])
    combined=[[],[],[]]
    if out.exists():
        raise FileExistsError(out)
    parts.mkdir(exist_ok=True)
    for i,(sp,turn,q,pool) in enumerate(cells):
        if part is not None and i!=part:
            continue
        dest=parts/str(i)
        if part is not None and not dest.exists():
            print("Starting",i,sp,turn,flush=True)
            with TemporaryDirectory(prefix="dna1685_") as tmp:
                result=evaluate(cohort[0],cohort[2],sp,turn,q,pool,Path(tmp)/"search")
            publish(dest,result,spec,i)
        data=read_part(dest,spec,i,sp,turn,len(pool)+len(q["val"])+len(q["test"]))
        for table,rows in zip(combined,data):
            table.extend(rows)
        print("Verified",i,sp,turn,flush=True)
    if part is None:
        with TemporaryDirectory(dir=out.parent,prefix="checked1685_") as tmp:
            candidate=Path(tmp)/"combined"
            publish(candidate,combined,spec,"all")
            grid,_=plans(cohort,history,rotation,candidate)
            require(len(grid)==24, "Incomplete training grid")
            if out.exists():
                raise FileExistsError(out)
            candidate.rename(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapping","reference","history","rotation","parts","out"):
        p.add_argument("--"+name,type=Path,required=True)
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument("--part",type=int,choices=range(6))
    action.add_argument("--join",action="store_const",dest="part",const=None)
    run(**vars(p.parse_args()))
