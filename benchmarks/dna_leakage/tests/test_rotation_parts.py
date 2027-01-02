import pytest
from rotation_parts import ARMS,publish,read_part


def test_search_receipts_bind_input_order_and_files(tmp_path):
    d=tmp_path/"search"
    def row(arm):
        return dict(source="mouse",rotation=2,method=arm)
    data=([row(a) for a in ARMS],[row("family")]*2200,[row("visible")]*3)
    publish(d,data,dict(rotation="original"),5)
    assert len(read_part(d,dict(rotation="original"),5,"mouse",2,3)[1])==2200
    for args in (("changed",5,"mouse",2,3),("original",4,"mouse",2,3),
                 ("original",5,"human",2,3),("original",5,"mouse",2,4)):
        with pytest.raises(ValueError):
            read_part(d,dict(rotation=args[0]),*args[1:])
    (d/"visible.tsv").write_text("changed")
    with pytest.raises(ValueError,match="Corrupt"):
        read_part(d,dict(rotation="original"),5,"mouse",2,3)
