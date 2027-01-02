import pytest

from brier_components import decompose


def arms():
    key = dict(slot=20, assay="atac", source="mouse", mode="shared", role="test",
               stage="selected", arch="nt_tuned", tissue="lung", endpoint="binary",
               n=2, groups=2, part="all")
    # y=(0,1), hf=(.25,.25), family=(.25,.75)
    return (dict(key, method="hf_w7_t25", constant=.3125, observed=.3125,
                 net=0, spread_cost=0, pairing_gain=0),
            dict(key, method="family", constant=.25, observed=.0625,
                 net=.1875, spread_cost=.0625, pairing_gain=.25))


def test_target_variance_cancels():
    assert decompose(*arms()) == dict(bias=.0625, gain=.25, covariance=.25,
                                     variance=-.0625, net=.1875)


def test_wrong_role_and_orientation():
    h, f = arms()
    with pytest.raises(ValueError, match="ordered"):
        decompose(f, h)
    with pytest.raises(ValueError, match="role"):
        decompose(h, dict(f, role="zsv"))


def test_inconsistent_covariance():
    h, f = arms()
    with pytest.raises(ValueError, match="components"):
        decompose(h, dict(f, pairing_gain=.2))
