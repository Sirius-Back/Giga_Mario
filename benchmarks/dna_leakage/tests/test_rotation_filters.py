import numpy as np
import pytest

from rotation_filters import candidates, visible


def test_order_survives_group_removal():
    groups=dict(enumerate(["A","B","C","B","D","A","E"]))
    assert candidates([6,3,4,5,2],dict(val=[0],test=[1]),groups)==[6,4,2]


def test_hidden_group_cannot_enter_alignment():
    q=dict(val=[0],test=[1],zsv=[2],source_val=[3])
    blocks=np.array([0,1,2,3,0,1,2,3])
    np.testing.assert_array_equal(visible(q,[4,5],blocks),[4,5,0,1])
    for extra in (6,7,0,4):
        with pytest.raises(ValueError):
            visible(q,[4,5,extra],blocks)
