import numpy as np
import pytest

from rotation_mlp import grade, metrics, ROLES


def test_holdout_changes_scores_but_not_eligibility():
    y=np.tile([0.,1.],5)
    p=.8*y+.1
    roles={k:np.arange(2*i,2*i+2) for i,k in enumerate(ROLES)}
    a=metrics(y,p,roles)
    p[roles["zsv"]]=1-p[roles["zsv"]]
    b=metrics(y,p,roles)
    assert a["learned"]==b["learned"]==1 and b["test_gap"]==pytest.approx(.8)
    assert a["skill"]==b["skill"]
    assert not grade(dict(b,test_auc=.5)) and not grade(dict(b,val_constant=0))


def test_unusable_role_is_explicit():
    roles={k:np.array([0,1]) for k in ROLES}
    with pytest.raises(ValueError):
        metrics(np.zeros(2),np.zeros(2),roles)


def test_composition_mask_preserves_width_and_column_scale():
    from rotation_mlp import composition_only
    from tissue_fit import features
    rows=[dict(dna=dna) for dna in ("CG"*150,"A"*300,"CCGG"*75)]
    x=np.ones((3,261))
    x[:,:2]=[[1,150/299],[0,0],[1,75/299]]
    z=composition_only(x,rows)
    assert np.all(x[:,2:]==1) and not z[:,2:].any()
    train=np.array([0,1])
    np.testing.assert_array_equal(features(z,train)[:,:2],features(x,train)[:,:2])
    with pytest.raises(AssertionError):
        composition_only(x[::-1],rows)
    with pytest.raises(ValueError):
        composition_only(x,[dict(dna="N"*300)]*3)
