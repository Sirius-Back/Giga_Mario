import pytest

from role_composition import context, counts


def test_keep_zero_multiplicity_and_original_order():
    assert counts([2,0,1], ["x","z","y"], [1,2,2]) == [2,0,1]


@pytest.mark.parametrize("ids,draw", [([0,2],[0,2]), ([0,1],[1,2]), ([0,1],[1])])
def test_bad_baseline_or_draw(ids,draw):
    with pytest.raises(ValueError):
        counts(ids, ["x","y","x"], draw)


def test_missing_mgi_does_not_make_two_species_a_pair():
    rows = [dict(species=s,mgi=m,dna="GCGC") for m in ("","17") for s in ("human","mouse")]
    rows[0]["past"] = "0"
    got = list(context(rows, ["a","b","c","c"]))
    assert [r["paired_mgi"] for r in got] == [0,0,1,1]
    assert [r["historical"] for r in got] == ["0","NA","NA","NA"]
    assert got[2]["other_species"] == 1 and got[2]["panel_size"] == 2
    assert got[0]["gc"] == 4 and got[0]["cpg"] == 1


def test_graph_contact_is_not_an_mgi_pair():
    rows = [dict(species=s,mgi=m,dna="CG") for s,m in (("human","1"),("mouse","2"))]
    for r in context(rows, ["b","b"]):
        assert r["paired_mgi"] == 0 and r["other_species"] == 1
