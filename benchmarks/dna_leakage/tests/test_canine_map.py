import pytest

from canine_map import GAPS, NONBASE, spans, parse


def test_breaks_on_either_species_and_ambiguity():
    x,y=b"aaA--GttNAct",b"aa-T--ttGAcc"
    assert list(spans(x,y,GAPS))==[2,6]
    assert list(spans(x,y,NONBASE))==[2,2,3]
    with pytest.raises(ValueError):
        list(spans(x,y[1:],GAPS))


def test_dog_reference_and_reverse_cat_coordinates():
    s=b"a# id: 7\n score=2\ns canis_lupus_familiaris.10 2 3 + 5 AAA-\ns felis_catus.B1 1 4 - 5 GGGG\n"
    sizes={}
    assert list(parse(s,sizes))==[(("10",b"AAA-"),("B1",b"GGGG"))]
    for bad in [s.replace(b"1 4 -",b"2 4 -"),s.replace(b"3 +",b"4 +"),s.split(b"s felis")[0]]:
        with pytest.raises(ValueError):
            list(parse(bad,{}))
