import numpy as np
import pytest

from role_rotation import isolate, triples


def test_reproducible_complete_rotation():
    x=np.arange(48).reshape(12,4)
    t=triples(x)
    assert t.shape==(4,3)
    np.testing.assert_array_equal(t,triples(x))
    np.testing.assert_array_equal(np.sort(t.ravel()),np.arange(12))
    assert all(len(set(t[:,j]) & set(t[:,k]))==0 for j,k in [(0,1),(0,2),(1,2)])


def test_matching_ties_and_separation():
    t=triples([[0]*4]*3+[[100]*4]*3)
    assert {tuple(sorted(v)) for v in t}=={(0,1,2),(3,4,5)}
    with pytest.raises(ValueError):
        triples([[0]*4]*4)


def test_hidden_relatives_leave_pool_before_filtering():
    blocks=np.array([0,1,2,3,0,1,2,3,4])
    q=dict(val=[0],test=[1],zsv=[2],source_val=[3])
    np.testing.assert_array_equal(isolate([6,7,5,4,8],blocks,q),[5,4,8])
    with pytest.raises(ValueError,match="Leak"):
        isolate([4],blocks,dict(q,zsv=[5]))
    with pytest.raises(ValueError,match="Repeated"):
        isolate([4,4],blocks,q)
