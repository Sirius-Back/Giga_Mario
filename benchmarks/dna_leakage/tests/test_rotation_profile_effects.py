from rotation_profile_effects import compare,pair,stop


def sample(z,g,s):
    return dict(counts=(281,)*3,selection_skill=s,learned=True,zsv=z,gap=g,absolute_gap=abs(g),
                test_gap=g,absolute_test_gap=abs(g),val=z-g,test=z-g)


def test_matching_modes_and_filters_are_different():
    x,y=sample(.6,.3,.2),sample(.4,.1,.2)
    u,v=sample(.4,.2,.4),sample(.3,.1,.4)
    r=list(compare([x,y,u,v],"atac"))
    assert len(r)==5 and r[-1]["axis"]=="interaction"
    assert r[-1]["filters"] and not r[-1]["modes"] and not r[-1]["eligible"]
    assert r[-1]["gain"] and r[0]["eligible"]
    assert pair(dict(x,zsv_pass=0),dict(y,zsv_pass=1))["eligible"]
    assert not pair(x,dict(y,learned=False))["eligible"]


def test_common_epoch_uses_only_source_validation():
    h=[dict(source_val=abs(i-7),zsv=i) for i in range(20)]
    g=[dict(source_val=2*abs(i-10),zsv=-i) for i in range(20)]
    assert stop([h]*4)==7 and stop([h]*4+[g]*4)==10
