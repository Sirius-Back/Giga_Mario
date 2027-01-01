import pytest

from canine_references import annotation, sizes


def test_fasta_axes_fail_closed():
    data=b">A dna:chromosome chromosome:ref:A:1:4:1 REF\nACTG\n"
    assert sizes(data.splitlines(),"ref")=={"A":4}
    for bad in [data+data, data[:-2], data.replace(b":ref:",b":other:"), data.replace(b":A:",b":B:")]:
        with pytest.raises(ValueError):
            sizes(bad.splitlines(),"ref")


def test_all_annotation_features_must_fit_the_reference():
    headers=["#!genome-build ref","#!genome-build-accession acc"]
    record="A\tsrc\ttranscript\t1\t4\t.\t-\t.\tx"
    assert annotation(headers+[record],"ref","acc",{"A":4})["A"]==1
    for chroms,acc in [({"A":3},"acc"),({"B":4},"acc"),({"A":4},"bad")]:
        with pytest.raises(ValueError):
            annotation(headers+[record],"ref",acc,chroms)
