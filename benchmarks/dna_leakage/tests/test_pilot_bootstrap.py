from itertools import product

import numpy as np
import pytest

from pilot_bootstrap import AXES,KEYS,bootstrap,evaluate


def test_synchronized_groups_and_recomputed_absolute_gaps():
    a=np.array([.1,.2,.3,.4])
    x=np.column_stack([a,a])
    sampled=bootstrap(dict(val=x,test=x,zsv=x),repeats=100)
    for z in sampled.values():
        np.testing.assert_array_equal(z[:,0],z[:,1])
    assert np.std(sampled["gap"])>0
    np.testing.assert_allclose(sampled["absolute_gap"],abs(sampled["gap"]))
    assert sampled["absolute_gap"][0,0]==0
    with pytest.raises(ValueError):
        bootstrap(dict(val=np.array([[2],[0]]),test=x,zsv=x))


def test_unique_comparisons_and_direction():
    keys=list(product(*(AXES.get(k,("fixed",)) for k in KEYS)))
    val=np.full((3,len(keys)),.1)
    zsv=np.array([[.4 if k[0]=="nt" else .2 for k in keys]]*3)
    boot=bootstrap(dict(val=val,test=val,zsv=zsv),repeats=20)
    rows=list(evaluate(boot,keys))
    assert len(rows)==80
    for r in rows:
        assert r["joint_fraction"]==int(r["axis"]=="arch")
        assert r["zsv_low"]==pytest.approx(r["zsv_high"])
