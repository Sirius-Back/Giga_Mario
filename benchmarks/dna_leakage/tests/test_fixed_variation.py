from itertools import product
from statistics import stdev
import pytest

from fixed_variation import INITIAL, METRICS, REDUCTIONS, analyze, flip


def example():
    for draw,seed in product(range(11),INITIAL):
        value=100 if draw==0 else draw-5
        if seed==INITIAL[1]:
            value=-value
        yield dict(draw=draw,start=str(seed),source="mouse",assay="atac",tissue="liver",
                   endpoint="level",primary=1,stage="common",axis="interaction",
                   condition="single_minus_joint",learned=1,eligible=int(draw!=2),
                   gain=int(value>0),**{k:value for k in METRICS+REDUCTIONS})


def test_fixed_query_spread_omits_reference_and_preserves_pairing():
    spread,paired=analyze(list(reversed(list(example()))))
    assert len(spread)==20 and len(paired)==110
    a,b=spread[:2]
    assert a["sd"]==stdev(range(-4,6)) and (a["median"],b["median"])==(.5,-.5)
    assert a["flip_vs_reference"]==4 and a["comparable_flips"]==3
    assert a["eligible"]==9 and a["eligible_gains"]==5
    assert a["ties"]==1 and flip(0,-1)==flip(1,0)==0
    assert paired[0]["reference"]==1 and paired[0]["change"]==-200
    assert paired[5]["flipped"]==0 and paired[10]["change"]==-10
    assert sum(r["flipped"] for r in paired if r["metric"]=="zsv" and not r["reference"])==9


def test_reject_duplicate_missing_or_nonfinite_effects():
    data=list(example())
    for bad in (data[:-1],data+[data[0]],[dict(data[0],zsv=float("nan"))]+data[1:]):
        with pytest.raises(ValueError):
            analyze(bad)


def test_full_grid_and_distinct_interaction_counts():
    from fixed_variation import LABEL
    data=[]
    for sp,assay,tissue,endpoint,stage in product(("human","mouse"),("atac","ctcf"),
                ("liver","lung","kidney","stomach"),("level","shape"),("common","selected","last")):
        for axis,condition in (("filter",assay),("filter","shared"),("mode","hf_w7_t25"),
                               ("mode","family"),("interaction","single_minus_joint")):
            for r in example():
                data.append(dict(r,source=sp,assay=assay,tissue=tissue,endpoint=endpoint,stage=stage,
                                 axis=axis,condition=condition,primary=int((sp=="mouse")== (assay=="atac"))))
    spread,paired=analyze(data)
    assert len(spread)==7296 and len(paired)==40128
    assert len({tuple(r[k] for k in LABEL) for r in spread})==480
    assert sum(r["metric"]=="zsv" and r["axis"]=="interaction" for r in paired)==1056
