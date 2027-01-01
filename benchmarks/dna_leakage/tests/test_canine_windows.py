import gzip
from collections import defaultdict

import pytest

from canine_map import parse
from canine_windows import (add, assign, band, endpoints, match_runs, overlaps, sort_index,
                            transcripts, verify_bases, windows)


def test_center_after_gaps_and_reverse_strand(tmp_path):
    maf=(b"a# id: 8\n score=7\n"
         b"s canis_lupus_familiaris.10 1 9 + 12 A--TacgtaAA\n"
         b"s felis_catus.A1 2 10 - 15 AT-NACGTAAC\n")
    pair,=parse(maf,{},coordinates=True)
    row,=windows(pair,(4,))
    assert row["dog_start"]==4 and row["cat_start"]==5
    assert row["dog_dna"]==b"CGTA" and row["cat_dna"]==b"TACG"
    assert row["reverse"]==1 and row["matches"]==4
    path=tmp_path/"ref.fa.gz"
    with gzip.open(path,"wb") as f:f.write(b">A1 dna\nNNNNNta\ncgNNNNNN\n")
    verify_bases(path,[row],"cat")
    assert "cat_dna" not in row
    with pytest.raises(ValueError,match="FASTA mismatch"):
        verify_bases(path,[dict(row,cat_dna=b"AAAA")],"cat")


@pytest.mark.parametrize("minus",[False,True])
def test_odd_flank_is_stable_in_dog_coordinates(minus):
    pair=(("10",b"AAAAA",2,5,minus,9),("B2",b"AAAAA",2,5,minus,9))
    r,=windows(pair,(4,))
    assert r["dog_start"]==r["cat_start"]==2
    assert r["reverse"]==0


def test_buffer_uses_gtf_inclusive_coordinates(tmp_path):
    path=tmp_path/"g.gz"
    with gzip.open(path,"wt") as f:f.write("1\t.\ttranscript\t5301\t5400\t.\t+\t.\tx\n")
    idx=transcripts(path,{"1"})["1"]
    assert overlaps(idx,0,300,5000)==0
    assert overlaps(idx,1,300,5000)==1
    assert overlaps(idx,10400,300,5000)==0
    assert overlaps(idx,10399,300,5000)==1


def test_partial_or_duplicate_placement_counts_against_uniqueness():
    index=defaultdict(endpoints)
    for start,end in ((301,500),(0,300),(299,301),(0,300)):
        add(index,"1",start,end)
    sort_index(index)
    assert overlaps(index["1"],0,300)==3
    assert overlaps(index["1"],300,1)==1
    assert [band(n,300) for n in [209,210,239,240]]==["lt70","70to80","70to80","ge80"]


def test_reverse_cigar_requires_every_column_and_correct_orientation():
    fields="A1 3000 100 1102 - 1 4000 200 1203 950 1005 60 tp:A:P cg:Z:500M2I3D500M".split()
    assert list(match_runs(fields))==[(602,1102,200),(100,600,703)]
    def query(x,y,rev=1):
        return dict(cat_start=x,width=300,dog="1",dog_start=y,reverse=rev,agree=0,primary=0)
    items=[query(100,903),query(301,702),query(602,400),query(603,399,0),query(604,397)]
    queries={"A1":([r["cat_start"] for r in items],items)}
    assign(fields,"P",queries)
    assert [r["primary"] for r in items]==[1,0,1,0,0]
    assign(fields,"S",queries)
    assert items[0]["agree"]==2 and items[0]["primary"]==1


def test_plus_cigar_with_boundary_indels():
    fields="A1 3000 100 1102 + 1 4000 200 1203 950 1005 60 tp:A:P cg:Z:500M2I3D500M".split()
    assert list(match_runs(fields))==[(100,600,200),(602,1102,703)]
    fields[8]="1204"
    with pytest.raises(ValueError,match="endpoint"):
        list(match_runs(fields))


def test_join_rejects_competing_contacts_on_either_genome(tmp_path,monkeypatch):
    import canine_windows as cw
    import zsv
    monkeypatch.setattr(zsv,"source_revision",lambda:"test")
    axes,fwd,back,out=[tmp_path/p for p in ("axes","fwd","back","out")]
    for p in (axes,fwd,back):p.mkdir()
    zsv.save(axes,[dict(species=sp,chrom=c,bases=6000) for sp,c in zip(cw.SPECIES,("1","A1"))])
    monkeypatch.setattr(cw,"AXES",cw.digest(axes/"scores.tsv"))
    rows=[dict(dog="1",cat="A1",dog_start=x,cat_start=x,width=300,band="ge80",
               reverse=0,intergenic=1,unique_maf=int(x!=4000)) for x in range(0,5000,1000)]
    zsv.save(fwd,cw.profile(rows,["intergenic","unique_maf"]),axes=cw.AXES,
             archive=cw.ARCHIVE,positions=cw.write(fwd/"positions.tsv",rows))
    path=back/"cat_to_dog.paf.gz"
    with gzip.open(path,"wt") as f:
        # Primary spans include a window already excluded by the one-way map.
        for q,t,n,k in [(0,0,5000,"P"),(1299,5200,50,"S"),(5100,2299,50,"I")]:
            print("A1",6000,q,q+n,"+","1",6000,t,t+n,n,n,60,"tp:A:"+k,
                  f"cg:Z:{n}M",file=f,sep="\t")
    zsv.save(back,[dict(kind=k,strand="+",records=1) for k in "PSI"],axes=cw.AXES,
             binary=cw.BINARY,flags=cw.FLAGS,sha256=cw.digest(path))
    cw.reverse(axes,fwd,back,out)
    with (out/"positions.tsv").open() as f:
        ledger=list(cw.csv.DictReader(f,delimiter="\t"))
    assert [int(r["placed"]) for r in ledger]==[1,1,1,1,0]
    assert [int(r["reciprocal"]) for r in ledger]==[1,0,0,1,0]
