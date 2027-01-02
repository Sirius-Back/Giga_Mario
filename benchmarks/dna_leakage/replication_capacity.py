"""Count potential new orthologue units without reading any response column."""
import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import math
from statistics import NormalDist

from external_tissue import INVENTORY
from frozen_tissue import EXTERNAL
from tissue_data import check

CANDIDATES="761005f3df1809b27b59ef70e3f6c9c57acb72c5d84d27ca3997381231bada8d"


def capacity(inventory,assigned,candidates):
    unused=defaultdict(set)
    used=set()
    for sp,_,_,family,flag in inventory:
        if sp not in ("human","mouse") or flag not in ("0","1"):
            raise ValueError("Invalid snapshot row")
        if flag=="0":
            unused[family].add(sp)
        else:
            used.add(family)
    if set(unused)&used or not assigned<=candidates<=set(unused):
        raise ValueError("Inconsistent family accounting")
    for label,removed in (("before_08",set()),("after_08",assigned),("after_candidate_screen",candidates)):
        pool=set(unused)-removed
        yield dict(stage=label,families=len(pool),paired=sum(len(unused[f])==2 for f in pool),
                   human_only=sum(unused[f]=={"human"} for f in pool),mouse_only=sum(unused[f]=={"mouse"} for f in pool))


def required(sd,delta):
    z=NormalDist().inv_cdf
    return math.ceil(((z(.975)+z(.8))*sd/delta)**2)


def run(root,out):
    def families(folder,digest):
        path=root/folder/"scores.tsv"
        check(path,digest,"sha256")
        with path.open() as f:
            return {r["family"] for r in csv.DictReader(f,delimiter="\t")}
    check(root/"inventory.tsv",INVENTORY,"sha256")
    with (root/"inventory.tsv").open(encoding="utf-8") as f:
        rows=list(capacity(csv.reader(f,delimiter="\t"),families("external",EXTERNAL),
                           families("candidates",CANDIDATES)))
    with out.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("minimum",required(.01412277,.002),"sensitivity",required(.01412277,.001))
    print("sha256",hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
