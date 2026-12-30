import numpy as np
import pytest

from external_fit import transform
from nt_seed_audit import digest
from rotation_heads import FEATURES, WIDTHS, padded


@pytest.mark.parametrize("model",sorted(FEATURES))
def test_padded_representations(model):
    x=np.random.default_rng(42).normal(size=(6,WIDTHS[model]))
    ids=np.arange(5)
    train=ids[:3]
    target=np.zeros((5,512))
    target[:,:x.shape[1]]=x[ids]
    fingerprint=digest(target.astype("<f8").tobytes())
    z=padded(x,ids,model,fingerprint)
    assert z.shape==(6,512)
    u=transform(z,train,False)
    np.testing.assert_allclose(u[train].std(axis=0)[:x.shape[1]],1.)
    assert not u[:,x.shape[1]:].any()
    x[5]=np.nan
    np.testing.assert_array_equal(padded(x,ids,model,fingerprint)[ids],target)
    with pytest.raises(ValueError):
        padded(x,ids[::-1],model,fingerprint)
    x[4]=np.nan
    with pytest.raises(ValueError):
        padded(x,ids,model,fingerprint)
