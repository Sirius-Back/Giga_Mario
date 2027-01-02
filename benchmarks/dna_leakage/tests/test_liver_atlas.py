import pytest

from liver_atlas import donors, taxon


def item(run="x",donor="d",species="Felis catus",sample="s",source="src"):
    return {"Characteristics[organism]":species,"Characteristics[individual]":donor,
            "Characteristics[sex]":"female","Characteristics[organism part]":"liver",
            "Comment[BioSD_SAMPLE]":sample,"Source Name":source,"Comment[ENA_RUN]":run}


def test_donors_not_runs():
    assert donors([item(),item(run="y",donor="d\u00a0")])=={("Felis catus","d","female")}
    assert taxon("Gorilla gorilla gorilla")=="Gorilla gorilla"
    for extra in [item(donor="b"),item(source="z"),item(sample="q"),item(species="Homo sapiens")]:
        with pytest.raises(ValueError):
            donors([item(),extra])
