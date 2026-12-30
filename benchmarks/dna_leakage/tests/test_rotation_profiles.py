from itertools import product

import pytest

import rotation_profiles as rp


def test_profiles_cross_every_factor_once():
    cells=[(sp,t,arm,(sp,t,arm),{}) for sp,t,arm in product(rp.SOURCES,range(3),rp.ARMS)]
    keys=set()
    for i in range(12):
        jobs=list(rp.configs(cells,i))
        assert len({tag["folder"] for tag,q in jobs})==len(jobs)==12
        for tag,q in jobs:
            assert q==(tag["source"],tag["rotation"],tag["method"])
            keys.add((*q,tag["arch"],tag["start"],tag["mode"]))
    assert len(keys)==144
    with pytest.raises(ValueError):
        list(rp.configs(cells,-1))
    with pytest.raises(ValueError):
        list(rp.configs(cells[:-1],11))


def test_profiles_preflight_rejects_altered_coverage(monkeypatch):
    monkeypatch.setattr(rp,"describe",lambda *_:[{"n":281}])
    m=dict(rp.protocol(),scores_sha256=rp.PREFLIGHT)
    rp.verify_preflight(m,[{"n":"281"}],None,None)
    with pytest.raises(ValueError):
        rp.verify_preflight(m,[{"n":"280"}],None,None)
    with pytest.raises(ValueError):
        rp.verify_preflight(dict(m,batch_seed=42),[{"n":"281"}],None,None)
