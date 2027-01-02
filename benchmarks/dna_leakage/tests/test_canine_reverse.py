import pytest

from canine_reverse import spans, validate


def test_insertion_and_deletion_use_different_axes():
    assert spans("5M2I3M1D")== (10,9)
    for invalid in ("", "5M0D", "2S4M", "2M5X", "5D", "4M3"):
        with pytest.raises(ValueError):
            spans(invalid)


def test_paf_checks_both_axes_and_keeps_secondary():
    record="A1\t30\t1\t11\t-\t1\t25\t0\t9\t7\t11\t2\ttp:A:S\tcg:Z:5M2I3M1D"
    cat,dog={"A1":30},{"1":25}
    assert validate(record,cat,dog)==("S","-")
    for bad in (record.replace("2I","1I"),record.replace("25","31"),record.replace("tp:A:S","tp:A:X")):
        with pytest.raises(ValueError):
            validate(bad,cat,dog)
