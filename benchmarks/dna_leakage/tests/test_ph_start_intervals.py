from itertools import product

import numpy as np
import pytest

from ph_start_intervals import ARMS, ENCODERS, HEADS, STAGES, differences


def panel():
    return list(product(HEADS, sum(ENCODERS.values(), ()), ("atac","shared"), ARMS, STAGES))


def test_same_draws_for_two_stops_and_pretrained_once():
    keys = panel()
    values = np.array([(1 if arm=="family" else 3) * (2 if stage=="selected" else 1)
                       + (5 if enc=="pretrained" else 0)
                       for _,enc,_,arm,stage in keys], dtype=float)
    a = values[None,:]+np.arange(6)[:,None]
    rows = list(differences({"zsv":a}, keys, "atac"))
    assert len(rows)==36
    for r in rows:
        expected = {"filter":{"selected":4, "last":2, "selected_minus_last":2},
                    "mode":dict.fromkeys((*STAGES,"selected_minus_last"),0),
                    "initialization":{"selected":-5, "last":-5, "selected_minus_last":0}}
        assert r["zsv"]==r["zsv_low"]==r["zsv_high"]==expected[r["axis"]][r["stage"]]
    with pytest.raises(ValueError, match="Duplicate fit"):
        list(differences({"zsv":a}, keys+[keys[0]], "atac"))


def test_recompute_absolute_gaps_before_averaging():
    keys = panel()
    a = np.array([0 if arm=="family" else [-1,0,1][HEADS.index(head)]
                  for head,_,_,arm,_ in keys])
    a = np.tile(a,(4,1))
    rows = list(differences({"gap":a, "absolute_gap":abs(a)}, keys, "atac"))
    for r in rows:
        if r["axis"]=="filter" and r["stage"]=="selected":
            assert r["gap"]==0 and r["absolute_gap"]==pytest.approx(2/3)
