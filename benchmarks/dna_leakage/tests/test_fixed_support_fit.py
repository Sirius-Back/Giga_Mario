from itertools import product

import pytest
from fixed_support_fit import ARMS,INITIAL,MODES,configurations


def fixture():
    entries=[]
    previous=[]
    for sp,m in product(("human","mouse"),ARMS):
        same=sp=="human" and m==ARMS[0]
        old=sp+m
        new=old if same else old+"2"
        tag=dict(source=sp,method=m,draw=2,before=390,prior=old,assignment=new,reuse=int(same))
        entries.append((tag,{}))
        for seed,mode in product(INITIAL,MODES):
            previous.append(dict(source=sp,method=m,draw="2",unique_train="390",assignment=old,
                                 start=str(seed),mode=mode,folder=f"{sp}_{m}_{seed}_{mode}"))
    return entries,previous


def test_reuse_exactly_six_from_one_unchanged_arm():
    entries,previous=fixture()
    jobs=list(configurations(entries,previous))
    assert len(jobs)==24 and sum(t["reuse"] for t,q,r in jobs)==6
    entries[0][0]["reuse"]=0
    with pytest.raises(ValueError,match="reuse"):
        list(configurations(entries,previous))


def test_wrong_draw_and_duplicate_receipts_are_rejected():
    entries,previous=fixture()
    previous[1]["draw"]="1"
    with pytest.raises(ValueError,match="original"):
        list(configurations(entries,previous))
    with pytest.raises(ValueError,match="Missing"):
        list(configurations(entries,previous[:-1]+[previous[0]]))
