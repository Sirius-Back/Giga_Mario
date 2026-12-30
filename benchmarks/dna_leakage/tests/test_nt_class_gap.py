import numpy as np
import pytest

from nt_class_gap import conditional, split_gap


def test_prevalence_alone_can_reverse_an_ordinary_comparison():
    z = conditional([0,0,0,1], [.25]*4, [1,1,2,3])
    v = conditional([0,1,1,1], [.25]*4, [4,5,6,6])
    assert z["groups0"] == 2 and z["n"] == 4 and z["positives"] == 1
    assert split_gap(z, v) == dict(gap=-.25, mixture=-.25, within=0., equal_gap=0.)


def test_symmetry_preserves_signed_differences():
    z = conditional([0,1,1], [.3,.1,.8], [1,2,2])
    v = conditional([0,0,1], [.1,.4,.6], [3,3,4])
    a, b = split_gap(z, v), split_gap(v, z)
    assert a["within"] == pytest.approx(a["equal_gap"])
    assert a["mixture"] != 0
    for k in a:
        assert a[k] == pytest.approx(-b[k])


def test_conditional_effect_at_fixed_unequal_prevalence():
    v = conditional([0,0,0,1], [.5]*4, [0,1,2,2])
    z = conditional([0,0,0,1], [0,0,0,0], [3,4,5,6])
    assert split_gap(z, v) == dict(gap=0., mixture=0., within=0., equal_gap=.25)


@pytest.mark.parametrize("y,p", [([0,0],[.5,.9]), ([1,0],[1.1,.2]), ([1,0],[np.nan,0]), ([1,0],[.6])])
def test_invalid_probabilities_or_unidentified_class(y,p):
    with pytest.raises(ValueError):
        conditional(y,p,[1,2])
