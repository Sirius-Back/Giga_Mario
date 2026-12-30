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
