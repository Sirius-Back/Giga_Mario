import numpy as np
import pytest

from nt_shared_support import balance, effective, stratum


def test_minimum_across_three_roles_and_absent_bins():
    weights,n,k = balance(dict(val=[0,0,1,1,1,5], test=[0,1,1,1,5], zsv=[0,0,1,1,3]))
    assert (n,k)==(3,2)
    np.testing.assert_allclose(weights["val"],[1/6,1/6,2/9,2/9,2/9,0])
    np.testing.assert_allclose(weights["zsv"],[1/6,1/6,1/3,1/3,0])
    np.testing.assert_allclose(weights["test"],[1/3,2/9,2/9,2/9,0])


def test_duplicates_reduce_effective_groups():
    n,e = effective(["a","a","b","c"],np.array([.25,.25,.5,0]))
    assert n==2 and e==pytest.approx(2)


def test_pairwise_overlap_is_insufficient():
    with pytest.raises(ValueError,match="No shared"):
        balance(dict(val=[0,1],test=[1,2],zsv=[0,2]))


def test_composition_bins_do_not_use_labels():
    r=dict(paired_mgi=1,gc=150,cpg=10,ctcf_liver=1)
    assert stratum(r)==stratum(dict(r,ctcf_liver=0))==(1,10,2)
    assert stratum(dict(r,gc=149,cpg=9))==(1,9,1)
    with pytest.raises(ValueError):
        stratum(dict(r,gc=15))
