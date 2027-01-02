import numpy as np
import pytest

from source_baselines import compare, decompose, independent


def test_scale_can_reverse_rank_without_changing_loss():
    x=decompose(.16,.18,.17,.22,.20)
    assert x["original"]<0<x["raw"] and x["reversal"]==1
    assert x["loss_component"]+x["scale_component"]==pytest.approx(x["original"])
    assert x["calibrated"]==pytest.approx(.1)
    y=decompose(.18,.16,.22,.17,.20)
    for k in ("raw","original","pooled","calibrated","loss_component","scale_component"):
        assert x[k]==pytest.approx(-y[k])


def test_common_null_and_positive_denominators():
    x=decompose(.16,.18,.2,.2,.2)
    assert x["scale_component"]==0 and x["original"]==pytest.approx(x["pooled"])
    with pytest.raises(ValueError):
        decompose(.1,.2,0,.2,.2)


def test_one_record_per_unseen_group():
    ids=independent([4,3,2,1],np.array([0]),np.array([5,6,6,5,8]))
    assert ids.tolist()==[1,4]


def test_gate_has_no_external_input():
    a=dict(train=1,source_val=1,val=1,test=1,source_loss=.1,source_null=.2,skill=.5)
    b=dict(own=.2,shared=.25,p_cal=.3,p_val=.4,p_train=.5,available=20,n=18)
    args=dict(hf_w7_t25=b,family=b)
    x=compare(dict(hf_w7_t25=a,family=a),args)
    assert x["learned"]==1 and x["calibrated"]==0
    assert x==compare(dict(hf_w7_t25=dict(a,zsv=0),family=dict(a,zsv=1)),args)
    assert not compare(dict(hf_w7_t25=dict(a,test=0),family=a),args)["learned"]
