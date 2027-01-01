import pytest

from liver_edges import NEW, summarize


DOG, CAT, PIG = sorted(NEW)
HUMAN = "homo_sapiens"


def edge(a, b, key="1", kind="ortholog_one2one", high="1"):
    return a, b, kind, high, key, a[1]+"p", b[1]+"p"


def double(a, b, key="1"):
    return [edge(a, b, key), edge(b, a, key)]


def test_reciprocal_requires_matching_gene_protein_and_evidence():
    a, b = (DOG, "d"), (CAT, "c")
    for back in (edge(b, a, "2"), edge(b, a, high="0"), edge(b, a)[:-1]+("other",)):
        result, missing = summarize([edge(a, b), back], set())
        assert not missing and result[0]["reported"] == 1 and result[0]["reciprocal"] == 0


def test_weak_paralog_and_third_species_carry_historical_contact():
    a, b, c, d = (DOG, "d"), (CAT, "c"), (DOG, "d2"), (CAT, "c2")
    old, carrier = (HUMAN, "h"), (PIG, "p")
    stream = double(a, b)+double(c, d, "2")+[
        edge(b, d, kind="within_species_paralog", high="0"),
        edge(d, carrier, high="0"), edge(old, carrier)]
    result, missing = summarize(stream, {old, (HUMAN, "unresolved")})
    row = result[0]
    assert missing == 1 and row["reciprocal"] == 2 and row["components"] == 1
    assert row["outside_panels"] == row["outside_nine_species"] == row["retained_pairs"] == 0


def test_only_historical_panel_contact_excludes_from_panel_count():
    # Identical local names across different species must remain separate.
    a, b = (DOG, "x"), (CAT, "x")
    c, d = (DOG, "a"), (CAT, "b")
    result, _ = summarize(double(a, b)+double(c, d, "2")+[edge(c, (HUMAN, "x"))], set())
    assert result[0]["outside_nine_species"] == 1
    assert result[0]["outside_panels"] == 2


def test_conflicting_reciprocal_assignments_fail():
    a = (DOG, "a")
    with pytest.raises(ValueError, match="Conflicting"):
        summarize(double(a, (CAT, "b"))+double(a, (CAT, "c"), "2"), set())


def test_unilateral_contact_still_links_families():
    a, b = (DOG, "d"), (CAT, "c")
    c, d = (DOG, "d2"), (CAT, "c2")
    result, _ = summarize(double(a, b)+double(c, d, "2")+[edge(a, d, "3")], set())
    assert result[0]["reported"] == 3 and result[0]["reciprocal"] == 2
    assert result[0]["components"] == 1
