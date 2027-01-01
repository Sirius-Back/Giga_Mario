import pytest

from livestock_chronology import chronology, experiment


def test_conflicting_dates_do_not_correct_the_year():
    assert chronology("2016-06-02", "2015-10-26", "2015-10-27") == dict(
        prep_days=-220, seq_days=-219, conflict=1)
    assert chronology("2016-06-02", "2017-09-11", "2017-10-03")["conflict"] == 0
    assert chronology("2016-06-02", "2017-10-03", "2017-09-11")["conflict"] == 1


def test_wrong_run_rejected_before_assay_check(tmp_path):
    (tmp_path/"R.xml").write_text('<RUN_SET><RUN accession="R"><EXPERIMENT_REF accession="X"/></RUN></RUN_SET>')
    with pytest.raises(ValueError,match="another experiment"):
        experiment(tmp_path,"S","Y","2016-06-02","ATAC-seq",("E","R"))
