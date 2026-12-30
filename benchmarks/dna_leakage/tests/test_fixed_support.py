from collections import Counter
import numpy as np
import pytest

from fixed_support import target,remap


def test_reconcile_high_copy_bins_without_changing_support():
    original=Counter({0:4,1:8,2:4})
    assert target(original,Counter({4:1}))==Counter({0:4,1:10,2:1,4:1})
    assert target(original,Counter({2:1}))==original
    for mandatory in (Counter({0:5}),Counter({4:2}),Counter({4:1,2:2})):
        with pytest.raises(ValueError):
            target(original,mandatory)


def test_locked_groups_remain_in_the_same_slots_and_omissions_stay_absent():
    old=np.array([1,1,1,2,3,3])
    goal=Counter({0:1,1:4,2:1})
    new=remap(range(6),old,{0,2,3},goal,42)
    assert set(new)=={1,2,3,4,5}
    np.testing.assert_array_equal(new[3:],old[3:])
    np.testing.assert_array_equal(new,remap(range(6),old,{0,2,3},goal,42))
    np.testing.assert_array_equal(new,remap(range(6),new,{0,2,3},goal,17))
    with pytest.raises(ValueError):
        remap(range(6),old,{1},goal,42)
