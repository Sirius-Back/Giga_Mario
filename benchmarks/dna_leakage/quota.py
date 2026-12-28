"""Require three usable roles before a benchmark may train."""
from collections import Counter
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def allocate_checked(groups, seed, ratios=(.8,.1,.1), strata=None, support=None):
    from src.splits.sbs.assign import _assign_folds_to_train_test
    sizes = Counter(groups.values())
    if not groups or any(g in (None,"") for g in sizes):
        raise ValueError("Missing groups")
    n = len(groups)
    target = dict(zip(("train","test","val"),ratios,strict=True))
    if not all(math.isfinite(x) and x>0 for x in ratios) or not math.isclose(sum(ratios),1):
        raise ValueError("Invalid fractions")
    stats = dict(n=n,groups=len(sizes),largest=max(sizes.values()))
    stats.update({"target_"+r:round(n*w,4) for r,w in target.items()})
    labels = _assign_folds_to_train_test(sorted(sizes),seed=seed,fold_strata=strata,
                                         ratios=ratios,fold_sizes=sizes)
    roles = {i:labels[g] for i,g in groups.items()}
    for r in target:
        q = [i for i in roles if roles[i]==r]
        stats[r+"_n"] = len(q)
        if support is not None:
            stats[r+"_positive"] = sum(support[i] for i in q)
    bad = [r for r,w in target.items() if not stats[r+"_n"] or
           abs(stats[r+"_n"]-n*w)>max(1,n*.01)]
    reason = "quota" if bad else ""
    if support is not None and any(not 0<stats[r+"_positive"]<stats[r+"_n"] for r in target):
        reason = "class_support" if not bad else reason
    return ({} if reason else roles),dict(**stats,status="infeasible" if reason else "ok",reason=reason)
