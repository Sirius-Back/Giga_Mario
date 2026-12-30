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
