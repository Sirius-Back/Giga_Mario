import pytest
from fixed_eligibility import check_host, eligibility
from rotation_profile_effects import compare


def record(z):
    x=dict(epoch=2,endpoint="level",zsv=z,gap=z-.2,test_gap=z-.2,absolute_gap=abs(z-.2),
           absolute_test_gap=abs(z-.2),zsv_n=293,zsv_pass=int(z<.3),pass_skill=int(z<.3),selection_skill=.5)
    for k in ("train","source_val","val","test"):
        x.update({k:.2,k+"_null":.4,k+"_rho":.5,k+"_pass":1,k+"_n":425})
    return x


def test_holdout_loss_can_change_gain_but_never_eligibility():
    def measurements(z):
        g=[eligibility(record(v)) for v in (z,.25,.23,.26)]
        return list(compare(g,"atac"))
    a,b=measurements(.4),measurements(.2)
    assert a[0]["gain"] and not b[0]["gain"]
    assert all(r["eligible"] for r in a+b)
    assert not eligibility(dict(record(.1),test_rho=-.1,test_pass=0))["learned"]


def test_cross_node_pilot_is_diagnostic_only():
    check_host("kraken",10,False)
    check_host("orthrus-1",0,True)
    for args in (("orthrus-1",0,False),("orthrus-1",1,True),("kraken",0,True),("kraken",11,False)):
        with pytest.raises(ValueError):
            check_host(*args)
