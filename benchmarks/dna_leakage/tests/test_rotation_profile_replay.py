import numpy as np
import pytest
import rotation_profile_replay as rr


def test_forecast_digest_keeps_order_and_excludes_role_names():
    a=dict(ids=np.arange(4),train=np.array([0]),test=np.array([1]),zsv=np.array([2]),
           source_val=np.array([3]),output=np.arange(4)*.1)
    assert rr.digest(a)==rr.digest(dict(a,test=a["zsv"],zsv=a["test"]))
    for field in ("ids","train","output","source_val"):
        assert rr.digest(a)!=rr.digest(dict(a,**{field:a[field]+1}))


def test_quantitative_curves_replay_one_real_fit(tmp_path):
    torch=pytest.importorskip("torch")
    from quantitative_fit import fit
    torch.set_num_threads(1)
    rng=np.random.default_rng(42)
    seq=["A"*(300-i)+"C"*i for i in range(40)]
    q=dict(zip(("train","source_val","val","test","zsv"),np.split(np.arange(40),5)))
    targets=(rng.random((40,8)),rng.dirichlet(np.ones(60),size=(40,8)),np.ones((40,8),dtype=int))
    p=tmp_path/"model"
    tag=dict(mode="atac",arch="gc_cpg",start=164001)
    fit(seq,targets,q,"atac","gc_cpg",rr.ORDER,p,initial_seed=tag["start"])
    h=list(rr.curves(p,tag,q,seq,targets))
    assert len(h)==160 and len({r["forecast"] for r in h})==1
    assert all(r["learned"]==all(r[k+"_pass"] for k in ("train","source_val","val","test")) for r in h)
    with pytest.raises(ValueError,match="Initialization"):
        list(rr.curves(p,dict(tag,start=15520),q,seq,targets))
