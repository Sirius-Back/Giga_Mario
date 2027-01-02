import numpy as np
import pytest
import rotation_panel as rp


def test_depth_strata_include_empty_windows():
    assert rp.coverage([0,1,9,10,19,20,100])==dict(n=7,empty=1,low=2,middle=2,high=2)
    for bad in ([],[-1],[1.5],[[3]]):
        with pytest.raises(ValueError):
            rp.coverage(bad)


def test_wrong_species_or_duplicate_training_record(monkeypatch):
    roles=dict(zip(rp.ROLES,np.split(np.arange(1543),[550,700,981,1262])))
    rows=[dict(species="human" if i<700 else "mouse") for i in range(1543)]
    monkeypatch.setattr(rp,"check_windows",lambda *a:None)
    rp.check_roles(rows,roles,"human")
    with pytest.raises(ValueError,match="Different species"):
        rp.check_roles(rows,roles,"mouse")
    roles["train"][0]=1
    with pytest.raises(ValueError,match="Unexpected quantitative split"):
        rp.check_roles(rows,roles,"human")
