import numpy as np
import pytest

from nt_transfer import ROLES, fit, pooled
from ph_tissue_replay import by_tissue, check_replay, memoize
from profile_panel import sha

torch = pytest.importorskip("torch")


def test_only_identical_frozen_batches_reused():
    net = torch.nn.Linear(2, 1).eval().requires_grad_(False)
    calls = []
    def compute(model, x):
        calls.append(1)
        return model(x)
    f = memoize(net, compute)
    x = torch.eye(2)
    for batch in (x, x.clone(), x.flip(0)):
        torch.testing.assert_close(f(net, batch), net(batch))
    assert len(calls) == 2
    with pytest.raises(ValueError):
        f(torch.nn.Linear(2, 1), x)
    with pytest.raises(ValueError):
        f(net.train(), x)


def test_archive_unchanged_and_every_epoch_reproduced(tmp_path, monkeypatch):
    from types import SimpleNamespace
    class Tiny(torch.nn.Module):
        def forward(self, ids, attention_mask):
            v = ids.float().unsqueeze(-1).expand(-1, -1, 512)
            return SimpleNamespace(last_hidden_state=v)
    monkeypatch.setattr("ph_tissue_replay.EPOCHS", 2)
    q = {k:np.arange(6*i, 6*i+6) for i, k in enumerate(ROLES)}
    y = np.tile([[0,1]*4, [1,0]*4], (15,1)).astype(float)
    x = np.random.default_rng(42).integers(10, size=(30,2,51))
    tag = dict(source="human", method="family", order=155400, draw=-1, origin="random", tune=0)
    net = Tiny()
    a, b = tmp_path/"original", tmp_path/"replay"
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        fit(net, x, y, q, "shared", False, "cpu", tag, a, epochs=2, batch=3)
        capture = []
        fit(net, x, y, q, "shared", False, "cpu", tag, b, epochs=2, batch=3,
            pool=memoize(net, pooled), epoch_predictions=capture)
    finally:
        torch.set_num_threads(before)
    ledger = {k:sha(a/(k+ext)) for k, ext in
              [("tissues",".tsv"), ("history",".tsv"), ("predictions",".npz")]}
    check_replay(a, b, ledger)
    records = list(by_tissue(a, capture, tag, "ctcf", "shared", y, q))
    assert len(records) == 8 and all(0 <= r["test_constant"] <= 1 for r in records)
    capture[0][:] = .25
    with pytest.raises(ValueError, match="metric mismatch"):
        list(by_tissue(a, capture, tag, "ctcf", "shared", y, q))
    (b/"history.tsv").write_text("changed")
    with pytest.raises(ValueError, match="trajectory"):
        check_replay(a, b, ledger)
