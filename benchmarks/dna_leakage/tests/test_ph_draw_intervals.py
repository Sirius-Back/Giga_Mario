import numpy as np
import pytest

from ph_draw_intervals import REPEATS, constant_loss, effects, ranges


def test_recompute_prediction_mean_in_each_resample():
    y = np.array([[0,1,1],[0,0,1]])
    p = np.array([[.2,.3,.4],[.2,.2,.3]])
    expected = ((y-p.mean(1,keepdims=True))**2).mean(1)
    np.testing.assert_allclose(constant_loss(y.mean(1),p.mean(1)),expected)


def test_gap_magnitude_before_contrast():
    def arm(x):
        def samples(v):
            return np.tile([v,.25,.5,.5],(REPEATS+1,1))
        return dict(val=samples(.1),test=samples(.1),zsv=samples(.1+x),
                    gap=samples(x),test_gap=samples(x),
                    absolute_gap=samples(abs(x)),absolute_test_gap=samples(abs(x)))
    r = effects([arm(-.05),arm(.02)])
    assert r["gap"]==pytest.approx(-.07)
    assert r["absolute_gap_lo"]==pytest.approx(.03)
    assert r["family_test_constant"]==pytest.approx(.15)
    with pytest.raises(ValueError):
        ranges(np.zeros(REPEATS))
