import pytest

from livestock_metadata import metadata, timing


def test_recorded_months_against_dates():
    assert timing("2014-03-16", "2016-06-02", 14) == (809, 1)
    assert timing("2014-08-04", "2015-01-21", 6) == (170, 0)
    with pytest.raises(ValueError):
        timing("2016-06-02", "2014-03-16", 14)


def test_parent_can_link_to_several_specimens(tmp_path):
    tags = "".join(f"<SAMPLE_ATTRIBUTE><TAG>sample has part</TAG><VALUE>{x}</VALUE></SAMPLE_ATTRIBUTE>"
                   for x in ("L", "K"))
    (tmp_path/"P.xml").write_text(f'<SAMPLE_SET><SAMPLE accession="P">{tags}</SAMPLE></SAMPLE_SET>')
    assert metadata(tmp_path, "P")[1]["sample has part"] == {"K", "L"}


def test_age_unit_required(tmp_path):
    tags = "<SAMPLE_ATTRIBUTE><TAG>animal age at collection</TAG><VALUE>14</VALUE></SAMPLE_ATTRIBUTE>"
    (tmp_path/"L.xml").write_text(f'<SAMPLE_SET><SAMPLE accession="L">{tags}</SAMPLE></SAMPLE_SET>')
    with pytest.raises(ValueError, match="units"):
        metadata(tmp_path, "L")
