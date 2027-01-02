import pytest

from ph_fixed_draws import grid, metadata, reference_heads


def test_crossed_training_only():
    for source, assay in (("human","ctcf"),("mouse","atac")):
        cells = list(grid(source))
        assert len(cells)==len(set(cells))==80
        assert {d for d,*_ in cells}==set(range(1,11))
        assert {m for *_,m in cells}=={assay,"shared"}
        assert {h for _,_,h,_ in cells}=={15520,171201}
        records = [dict(encoder="pretrained",head=h,method=a,mode=m,source=source,
                        encoder_sha="e",head_sha=str(h)) for d,a,h,m in cells if d==1]
        assert reference_heads(records,source,"e")[15520]=="15520"
        records[0]["head_sha"]="other"
        with pytest.raises(ValueError):
            reference_heads(records,source,"e")


def test_hashes_cannot_replace_losses():
    t = dict(source="mouse",method="family",assignment="a",draw=1,unique_train=360,
             val="digest",test="digest",source_val="digest",zsv="digest")
    detail = metadata(t,171201)
    assert detail["order"]==15520 and detail["seed"]==171201
    assert not set(detail).intersection(("val","test","source_val","zsv"))
