"""Locked simulation replication with fresh independent founders and outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
import new_domain
import validation_choice
from zsv import save

SEEDS=tuple(range(15050,15070))


def generate(seed,out):
    return list(new_domain.run(seed,out))


def run(out,choice,workers):
    out.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=[]
        for seed,rows in zip(SEEDS,pool.map(generate,SEEDS,repeat(out)),strict=True):
            results.extend(rows)
            print(seed,len(rows),flush=True)
    save(out,results,source=4096,query=256,weak=-.65,strong=2.,noise_sd=.2,seeds=SEEDS)
    validation_choice.run(out,choice,seeds=SEEDS)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--choice",type=Path,required=True)
    p.add_argument("--workers",type=int,choices=(1,2,3),default=1)
    run(**vars(p.parse_args()))
