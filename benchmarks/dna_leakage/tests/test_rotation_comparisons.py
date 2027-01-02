from itertools import product
import pytest

from rotation_comparisons import audit,contrast,pair,summarize,METHODS,SEEDS,TISSUES,ASSAYS


def example(z=.14,skill=.25):
    row=dict(train=.14,source_val=.20*(1-skill),val=.13,test=.13,zsv=z,
             learned=1,skill=skill,epoch=50)
    for k in ("train","source_val","val","test","zsv"):
        row[k+"_null"]=.2
        row[k+"_constant"]=.18
        row[k+"_auc"]=.7
        row[k+"_kin"]=0
    for role in ("val","test"):
        row[role+"_gap"]=z-row[role]
        row[role+"_absolute"]=abs(z-row[role])
    return row


def test_separate_matching_and_no_holdout_gate():
    a,b=example(.18),example(.14)
    assert pair(a,b)["three"]==1
    assert pair(a,example(.31))["eligible"]==1
    c,d=example(.155,.45),example(.14,.45)
    result=contrast((a,b),(c,d))
    assert result["filters"] and not result["modes"] and not result["eligible"]
    assert result["protected"]
    assert not contrast((a,b),(example(.155),example(.145)))["protected"]


def test_count_rotations_and_check_internal_control():
    data=[]
    for src,assay,tissue,seed,turn,stage,method in product(
            ("mouse","human"),ASSAYS,TISSUES,map(str,SEEDS),("0","1","2"),("selected","last"),METHODS):
        for mode in (assay,"shared"):
            z=.13 if method=="family" else (.16 if mode=="shared" else .18)
            data.append(dict(source=src,assay=assay,tissue=tissue,seed=seed,rotation=turn,stage=stage,
                             method=method,mode=mode,**example(z)))
    result=audit(data)
    assert len(result)==1728 and sum(r["mode"]=="interaction" for r in result)==576
    stats=list(summarize(result))
    assert len(stats)==432
    assert all(r["n"]==r["passed"]==6 and r["passed_both_seeds"]==3 for r in stats)
    with pytest.raises(ValueError):
        audit(data[:-1])
    with pytest.raises(ValueError):
        audit([dict(data[0],zsv_kin=1),*data[1:]])
    with pytest.raises(ValueError):
        audit([dict(data[0],test_auc=.49),*data[1:]])
    with pytest.raises(ValueError):
        list(summarize(result[1:]))
