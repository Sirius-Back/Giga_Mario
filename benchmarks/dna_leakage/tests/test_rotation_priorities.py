import numpy as np
import pytest
from rotation_priorities import priority


def test_priority_shared_across_rotations_and_methods():
    p={(0,"family"):list(range(900)),(1,"family"):list(reversed(range(900))),
       (0,"hf_w7_t25"):list(range(250,1050))}
    a=priority(p,0)
    b=priority(p,1)
    np.testing.assert_array_equal(a[0,"family"],a[1,"family"])
    assert not np.array_equal(a[0,"family"],b[0,"family"])
    x,y=a[0,"family"],a[0,"hf_w7_t25"]
    assert len(set(x))==len(set(y))==550
    np.testing.assert_array_equal(x[np.isin(x,y)],y[np.isin(y,x)])
    with pytest.raises(ValueError):
        priority({"bad":list(range(550))+[549]},0)
    with pytest.raises(ValueError):
        priority(p,20)


def test_priority_keeps_both_stops():
    pytest.importorskip("torch")
    from rotation_priorities import fit_stops, ROLES
    q={name:np.arange(j*8,j*8+8) for j,name in enumerate(ROLES)}
    x=np.random.default_rng(42).normal(size=(40,5))
    y=np.tile([[0.,1.]*4,[1.,0.]*4],(20,1))
    records,data=fit_stops(x,y,q,15520)
    assert len(records)==2
    epochs={r["stage"]:r["epoch"] for r in records}
    assert epochs["last"]==50 and 1<=epochs["selected"]<=50
    for stage in ("selected","last"):
        assert data["atac_"+stage].shape==(40,4)
