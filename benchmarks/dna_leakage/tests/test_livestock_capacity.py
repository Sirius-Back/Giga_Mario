from livestock_capacity import screens


def test_ignore_uncertainty_without_reintroducing_contacts():
    a=list(screens([dict(group=g,history_group=int(g==2),uncertain_group=int(g!=0))
                    for g in (0,1,1,2,2,2)]))
    assert len(a)==62
    assert (a[30]["groups"],a[30]["pairs"])==(1,1)
    assert (a[-1]["groups"],a[-1]["pairs"])==(2,3)
    assert all(r["possible"]==0 for r in a)
