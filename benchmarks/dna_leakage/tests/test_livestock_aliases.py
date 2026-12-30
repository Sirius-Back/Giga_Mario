import pytest

from livestock_aliases import identify


def test_new_biosample_same_faang_animal():
    first = identify(dict(sample_accession="SAMEA4454612", study_accession="PRJEB14330",
                          sample_alias="SSC_UCD_P348_Liv"))
    second = identify(dict(sample_accession="SAMN16245414", study_accession="PRJNA665194",
                           sample_alias="GSM4799623", sample_title="ATAC-seq from UC Davis FAANG pig liver rep P348"))
    assert first == second and first["donor"] == "SAMEA4454604"


def test_repeated_short_name_does_not_identify_donor():
    assert identify(dict(sample_accession="other", sample_alias="BTA_UCD_M08_Liv")) is None
    with pytest.raises(ValueError, match="attribution"):
        identify(dict(sample_accession="SAMN16245416", sample_title="ATAC-seq from UC Davis FAANG cattle liver rep M22"))
