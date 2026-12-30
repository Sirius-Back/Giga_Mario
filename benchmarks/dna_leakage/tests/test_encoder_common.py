import pytest

from encoder_common import ARCHS,FILTERS,ROLES,common,evaluate


def test_common_epoch_over_backbones():
    curves={(a,m,f):{i:dict(source_val=.1 if i in (4,5) else .3,zsv=i/20) for i in range(1,21)}
            for a in ARCHS for m in ("shared","atac") for f in FILTERS}
    assert common(curves,"atac")==4
    first=curves["ph","shared","family"]
    first[4]["zsv"]=.99
    assert common(curves,"atac")==4
    first[4]["source_val"]=.4
    assert common(curves,"atac")==5
    first[4]["source_val"]=float("nan")
    with pytest.raises(ValueError):
        common(curves,"atac")
    curves.pop(("ph","shared","family"))
    with pytest.raises(ValueError):
        common(curves,"atac")


def test_pilot_learning_does_not_depend_on_external_scores():
    row={k+s:v for k in ROLES for s,v in (("",.1),("_null",.2),("_auc",.75))}
    r=evaluate(dict(row,zsv=.4,zsv_auc=.3,gap=.3,test_gap=.3))
    assert r["learned"]==1 and r["skill"]==.5
    assert not evaluate(dict(row,test_auc=.5,gap=0,test_gap=0))["learned"]
    with pytest.raises(ValueError):
        evaluate(dict(row,gap=-.1,test_gap=0))
