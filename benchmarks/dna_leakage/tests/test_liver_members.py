"""The two SQL endpoints must both match the single high-confidence export row."""
import pytest

from liver_edges import NEW, summarize
from liver_members import reconstruct


DOG, CAT, PIG = sorted(NEW)


def tables():
    genes = [[str(i), name, genome, "coding"] for i, (name, genome) in enumerate(
        [("d", "473"), ("c", "240"), ("p", "211")], 1)]
    proteins = [[key+"0", name+"p", "ENSEMBLPEP", genome, key] for key, name, genome, _ in genes]
    homologs = [[hid, mid, "ortholog_one2one", "1"] for hid, mid in
                [("11", "147139"), ("12", "147757"), ("13", "105103")]]
    members = [[h, g, g+"0"] for h, geneset in (("11", "21"), ("12", "13"), ("13", "32")) for g in geneset]
    return genes, proteins, homologs, members


def export():
    return [((s, a), (t, b), "ortholog_one2one", "1", h, a+"p", b+"p")
            for s, t, a, b, h in ((DOG, CAT, "d", "c", "11"),
                                   (PIG, DOG, "p", "d", "12"), (PIG, CAT, "p", "c", "13"))]


def test_single_export_verified_against_both_members():
    sql = reconstruct(*tables())
    rows, _ = summarize(export(), set(), sql)
    assert all(r["sql_verified"] == r["components"] == 1 and "reciprocal" not in r for r in rows)
    assert all(r["reciprocal"] == 0 for r in summarize(export(), set())[0])


@pytest.mark.parametrize("index,value", [(0, (DOG, "bad")), (4, "90"), (5, "bad"), (6, "bad"), (3, "0")])
def test_export_disagreement_fails(index, value):
    rows = export()
    rec = list(rows[0])
    rec[index] = value
    with pytest.raises(ValueError, match="SQL and TSV"):
        summarize([tuple(rec), *rows[1:]], set(), reconstruct(*tables()))


def test_repeated_record_is_not_independent_evidence():
    with pytest.raises(ValueError, match="Duplicate directed"):
        summarize(export()*2, set(), reconstruct(*tables()))


def test_missing_member_rejected():
    args = tables()
    args[-1].pop()
    with pytest.raises(ValueError, match="two different genomes"):
        reconstruct(*args)


def test_wrong_sequence_owner_rejected():
    args = tables()
    args[1][0][-1] = "2"
    with pytest.raises(ValueError, match="Inconsistent sequence"):
        reconstruct(*args)


def test_wrong_species_set_rejected():
    args = tables()
    args[2][0][1] = "105103"
    with pytest.raises(ValueError, match="two different genomes"):
        reconstruct(*args)


def test_duplicate_member_id_rejected():
    args = tables()
    args[1].append(args[1][0])
    with pytest.raises(ValueError, match="Duplicate or invalid"):
        reconstruct(*args)

def test_single_export_without_members_cannot_publish_zeros(tmp_path, monkeypatch):
    import liver_edges
    monkeypatch.setattr(liver_edges, "sources", lambda *_: ({}, {}))
    monkeypatch.setattr(liver_edges, "history", lambda _: set())
    monkeypatch.setattr(liver_edges, "edges", lambda _: export())
    out = tmp_path/"bad"
    with pytest.raises(ValueError, match="Verify SQL members"):
        liver_edges.run(tmp_path, tmp_path, out)
    assert not out.exists()
