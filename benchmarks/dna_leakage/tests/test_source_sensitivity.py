import pytest
from source_sensitivity import KEY,SCALES,comparison,four


def example():
    r=dict(zip(KEY,["human","ctcf","macro","nt_tuned","21","last","ctcf"]),
           null_hf=.2,null_family=.2,null_cal=.2,loss_hf=.1,loss_family=.1,
           learned=1,original=0,calibrated=0,pooled=0)
    d=dict(hf_selection_skill=.5,family_selection_skill=.5)
    for k in ("hf","family"):
        d.update({k+"_zsv":.3,k+"_val":.2,k+"_test":.25,k+"_gap":.1,k+"_test_gap":.05})
    return r,d


def test_new_external_loss_never_decides_eligibility():
    r,d=example()
    a=comparison(r,d,True)
    b=comparison(r,dict(d,family_zsv=.24,family_gap=.04,family_test_gap=-.01),True)
    assert a["intersection"]==b["intersection"]==1 and not a["three"] and b["three"]
    assert not comparison(r,d,False)["intersection"]


def test_filter_and_mode_distances_are_distinct():
    r,d=example()
    a=comparison(r,d,True)
    b=dict(a,mode="shared",original_hf=.3,original_family=.3)
    result=four(a,b)
    assert result["original_filters"] and not result["original"] and not result["intersection"]
    assert result["pooled"] and not result["protected"]
    with pytest.raises(ValueError):
        four(a,dict(b,slot="22"))
