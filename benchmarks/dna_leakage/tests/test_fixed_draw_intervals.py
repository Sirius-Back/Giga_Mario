from pathlib import Path

import pytest

from fixed_draw_intervals import location, read_table, sha


def test_reuse_requires_identical_assignment():
    root = Path("example")
    prior = root/"kraken1641_6"
    assert location(root,6,"original",{}) == prior
    for changed in (False,True):
        rec = dict(reuse=str(int(not changed)),assignment="b" if changed else "a",prior="a")
        assert location(root,6,"balanced",rec) == (root/"balanced1707_6" if changed else prior)
        rec["reuse"] = str(int(changed))
        with pytest.raises(ValueError):
            location(root,6,"balanced",rec)


def test_control_table_is_digest_bound(tmp_path):
    p = tmp_path/"fits.tsv"
    p.write_text("draw\tstart\n6\t15520\n")
    meta = {"fits":sha(p)}
    assert read_table(tmp_path,meta,"fits") == [{"draw":"6","start":"15520"}]
    p.write_text("draw\tstart\n7\t15520\n")
    with pytest.raises(ValueError):
        read_table(tmp_path,meta,"fits")
