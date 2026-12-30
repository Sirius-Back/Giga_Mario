import pytest
from refit_eligibility import METRICS,eligible,protection


def test_source_tolerance_and_ordinary_checks_ignore_external_result():
    r=dict(train=1,source_val=1,val=1,test=1,difference=.05,balanced=1)
    assert eligible(dict(r,zsv=0)) and eligible(dict(r,zsv=1))
    for k in ("train","source_val","val","test"):
        assert not eligible(dict(r,**{k:0}))
    with pytest.raises(ValueError):
        eligible(dict(r,difference=.051))


def test_reduced_sensitivity_can_accompany_worse_external_performance():
    def row(d,x):
        return dict(hf_zsv=x,family_zsv=x-d,**{"delta_"+k:d for k in METRICS},
                    **{"magnitude_delta_"+k:.1 for k in METRICS})
    assert protection(row(.2,.3),row(.1,.4))==(True,True,False)
    assert protection(row(.2,.3),row(.1,.15))==(True,True,True)
    with pytest.raises(ValueError):
        protection(row(.2,.3),row(.15,.4))
