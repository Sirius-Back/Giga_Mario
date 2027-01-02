import pytest

from rotation_profile_roles import common, contrast, paired, ROLES


def rotations():
    curves, coverage = [], []
    for t in range(3):
        r = {k: (t+j) % 3 for j, k in enumerate(ROLES)}
        coverage.append({k: dict(empty=3, kin=0, order=str(x)) for k, x in r.items()})
        curves.append([dict(r, gap=r["zsv"]-r["val"], test_gap=r["zsv"]-r["test"],
                            picked=2, epoch=i, learned=True, selection_skill=.1,
                            counts=(278,)*3, source_val=abs(i-2)) for i in range(1,21)])
    return curves, coverage


def test_identical_forecasts_cancel_only_after_alignment():
    curves, coverage = rotations()
    rows = list(paired(curves, coverage, "shape", "family", common(curves*4)))
    assert len(rows) == 9
    for row in rows:
        assert row["gap"] == row["test_gap"] == 0 and row["original_gap"] != 0
        assert row["eligible"] and row["n"] == 278
    curves[0][7]["test"] += 1
    with pytest.raises(ValueError, match="Family fit drift"):
        list(paired(curves, coverage, "shape", "family", 1))


def test_held_out_error_cannot_select_or_gate():
    curves, _ = rotations()
    trio = [h[0] for h in curves]
    trio[0]["zsv"] += 100
    assert common(curves*4) == 1
    assert contrast(trio, 0)["gap"] == 100 and contrast(trio, 0)["eligible"]
    trio[1]["selection_skill"] += .06
    assert not contrast(trio, 0)["eligible"]
    trio[1]["selection_skill"] = .1
    trio[2]["learned"] = False
    assert not contrast(trio, 0)["eligible"]


def test_wrong_shape_denominator_rejected():
    curves, coverage = rotations()
    coverage[0]["zsv"]["empty"] = 0
    with pytest.raises(ValueError, match="denominator"):
        list(paired(curves, coverage, "shape", "family", 1))


def test_swapped_fingerprints_rejected_even_when_counts_match():
    from itertools import product
    from rotation_profile_roles import align, PRIMARY, CHANNELS, ARMS
    panel = [dict(source=sp, channel=ch, method=arm, role=k, rotation=t,
                  order=str((t+j) % 3)*64, n=281, empty=3, low=1, middle=2, high=275, kin=0)
             for sp, ch, arm, t in product(PRIMARY.values(), CHANNELS, ARMS, range(3))
             for j, k in enumerate((*ROLES, "source_val", "train"))]
    assert len(align(panel)) == 288
    panel[0]["order"], panel[1]["order"] = panel[1]["order"], panel[0]["order"]
    with pytest.raises(ValueError, match="Changed cohort"):
        align(panel)
