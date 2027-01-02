import numpy as np
import pytest

from draw_support import EFFECTS, SLOTS, compare, quartet, support


def sample():
    p = dict(slot="20", source="human", assay="ctcf", tissue="lung", arch="nt_tuned",
             endpoint="binary", stage="selected", mode="ctcf", match=1, with_net=1, all_three=1)
    draw = {}
    for arm, z, v, t in (("hf", .125, .375, .25), ("family", .0625, .125, .125)):
        draw.update({arm+"_zsv": z, arm+"_val": v, arm+"_test": t,
                     arm+"_gap": z-v, arm+"_test_gap": z-t})
    p.update(zsv=.0625, gap=-.1875, test_gap=-.0625, absolute_gap=.1875, absolute_test_gap=.0625)
    gate = dict(train=1, source_val=1, val=1, test=1, skill=.3, zsv=0)
    return p, draw, gate, gate.copy()


def test_negative_gaps_do_not_need_zsv_gate():
    r = compare(*sample())
    assert r["eligible"] and r["win"] and r["both_negative"] and r["ordinary_preserved"]
    assert not r["reversal"] and not r["both_positive"]


def test_reversed_delta():
    p, draw, h, f = sample()
    p["gap"] *= -1
    with pytest.raises(ValueError, match="Changed delta"):
        compare(p, draw, h, f)


def test_quartet_checks_modes_separately_and_preserves_external():
    r = compare(*sample())
    shared = dict(r, mode="shared", hf_skill=.4, family_skill=.4, family_zsv=.10)
    for k in EFFECTS:
        shared[k] = r[k] / 2
    q = quartet(r, shared)
    assert q["filters"] and not q["eligible"] and q["stable"] and not q["preserved"]
    shared.update(hf_skill=.33, family_skill=.33)
    assert quartet(r, shared)["eligible"]
    with pytest.raises(ValueError):
        quartet(r, r)


def test_empty_draw_is_undefined_not_failure():
    weights = np.eye(len(SLOTS), dtype=int) * len(SLOTS)
    empty = support([], weights)
    assert empty["boot_valid"] == 0 and empty["low"] is None
    d = support([dict(slot="21", tissue="lung", win=int(i < 2)) for i in range(3)], weights)
    assert d["boot_valid"] == 1 and d["low"] == d["high"] == 2/3
    assert d["slot_defined"] == 19 and d["tissue_defined"] == 3


def test_resample_whole_draw_and_count_all_eligible_rows():
    rows = [dict(slot="23", tissue="lung", win=1), dict(slot="23", tissue="liver", win=1),
            dict(slot="24", tissue="lung", win=0)]
    d = support(rows, np.ones((1, len(SLOTS)), dtype=int))
    assert d["rate"] == d["low"] == d["high"] == 2/3
    assert d["slot_min"] == 0 and d["slot_max"] == 1
    assert d["tissue_min"] == .5 and d["tissue_max"] == 1
