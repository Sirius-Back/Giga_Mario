import pytest

from role_history import flags, provenance
from tissue_panels import contacts
from windows import Components


def item(group="m", sp="human", dna="A"*300):
    return dict(mgi=group,species=sp,chrom="chr1",start=500,dna=dna,family=group)


@pytest.mark.parametrize("start,hit",[(300,False),(301,True),(799,True),(800,False)])
def test_historical_boundary(start,hit):
    library=[dict(chrom="chr1",start=start,dna="C"*200)]
    records=list(contacts([item(),item(sp="mouse")],{},library))
    assert bool(records[0][1])==hit
    assert not records[1][1]


def test_partner_and_transitive_history_are_distinct():
    rows=[item(),item(sp="mouse",dna="G"*300),item("n")]
    uf=Components(["m","n"])
    uf.link("m","n")
    lib=[dict(chrom="chr2",start=0,dna="C"*200)]
    results=flags(rows,uf,{},lib)
    out=[provenance(dict(r,past=1,block="m"),uf,results,["k562_word"]) for r in rows]
    assert [r["direct"] for r in out]==[0,1,0]
    assert [r["pair_hit"] for r in out]==[1,1,0]
    assert [r["k562_word"] for r in out]==[1,1,1]
    with pytest.raises(ValueError,match="Unexplained"):
        provenance(dict(rows[2],past=0,block="m"),uf,results,[])


def test_multiple_sources_survive():
    lib=[dict(chrom="chr1",start=500,dna="A"*200)]
    (_,reasons),=contacts([item()],{"m":{"rna","fish"}},lib)
    assert reasons=={"rna","fish","k562_word","k562_interval"}
