import gzip
import random

import pytest

from canine_groups import COMP, Components, analyze, placements, sequences, words


def panel():
    rng=random.Random(9381)
    def dna():return bytes(rng.choices(b"ACGT",k=300))
    return [dict(dog="1",dog_start=300*i,cat="A1",cat_start=300*i,reverse=0,
                 dog_dna=dna(),cat_dna=dna(),parent=i,placement=i,coherent=1,
                 band="lt70" if i%2==0 else "ge80") for i in range(6)]


def test_transitive_links_across_identity_bands_and_species():
    rows=panel()
    rows[1]["cat_start"]=299
    rows[2]["parent"]=1
    rows[3]["placement"]=2
    word=rows[3]["dog_dna"][-41:].translate(COMP)[::-1]
    rows[4]["cat_dna"]=word+rows[4]["cat_dna"][41:]
    result=analyze(rows)
    assert [r["groups"] for r in result if r["band"]=="all"]==[5,4,3,2]
    pooled,low,_,high=result[-4:]
    assert (pooled["largest"],low["largest"],high["largest"])==(5,3,2)
    assert rows[0]["word41"]==rows[4]["word41"]!=rows[5]["word41"]
    g=Components(range(len(rows)))
    words(rows,g,3)
    assert [g.find(i) for i in range(6)]==[0,1,2,3,3,5]


def test_unresolved_parent_excludes_entire_component():
    rows=panel()
    rows[0]["coherent"]=0
    rows[1]["placement"]=0
    rows[2]["parent"]=1
    result=analyze(rows)
    assert [r["retained"] for r in result if r["band"]=="all"]==[5,5,3,3]
    assert [r["word41_ok"] for r in rows]==[0,0,0,1,1,1]


def test_empty_screen_keeps_all_zero_denominators():
    result=analyze([])
    assert len(result)==16 and all(r["groups"]==r["pairs"]==r["largest"]==0 for r in result)


def test_paf_records_are_separate_from_chain_ids():
    rows=panel()[:3]
    rows[2]["reverse"]=1
    plus="A1 3000 0 600 + 1 3000 0 600 555 600 60 tp:A:P cg:Z:600M".replace(" ","\t")
    minus="A1 3000 600 950 - 1 3000 550 900 313 350 60 tp:A:P cg:Z:350M".replace(" ","\t")
    placements(rows,[plus,plus.replace("tp:A:P","tp:A:S"),minus])
    assert [r["placement"] for r in rows]==[1,1,3]
    with pytest.raises(ValueError,match="Ambiguous"):placements(rows,[plus,plus,minus])
    with pytest.raises(ValueError,match="Missing"):placements(rows,[plus])


def test_sequence_at_fasta_line_boundary(tmp_path):
    p=tmp_path/"ref.fa.gz"
    rows=panel()[:1]
    rows[0]["dog_start"]=1
    with gzip.open(p,"wb") as f:f.write(b">1 a\nNa\n"+b"c"*299+b"\n>2\nN\n")
    sequences(rows,p,"dog")
    assert rows[0]["dog_dna"]==b"A"+b"C"*299
    rows[0]["dog_start"]=0
    with pytest.raises(ValueError,match="Noncanonical"):sequences(rows,p,"dog")


def test_full_join_requires_verified_parents_and_keeps_dna_off_disk(tmp_path,monkeypatch):
    import json
    import canine_groups as g
    import zsv
    monkeypatch.setattr(zsv,"source_revision",lambda:"88531ca_test")
    axes,refs,back,paired,parents,out=[tmp_path/p for p in ("axes","refs","back","paired","parents","out")]
    for p in (axes,refs,back,paired,parents):p.mkdir()
    hashes={}
    for sp,(build,_),chrom,base in zip(g.SPECIES,g.BUILDS,("1","A1"),("A","T")):
        (refs/sp).mkdir()
        fa=refs/sp/f"{sp.capitalize()}.{build}.dna.toplevel.fa.gz"
        with gzip.open(fa,"wt") as f:f.write(">"+chrom+"\n"+base*300+"\n")
        hashes[fa.name]=g.digest(fa)
    zsv.save(axes,[dict(axis=1)],reference_hashes=hashes)
    monkeypatch.setattr(g,"AXES",g.digest(axes/"scores.tsv"))
    paf=back/"cat_to_dog.paf.gz"
    with gzip.open(paf,"wt") as f:
        print("A1",300,0,300,"-","1",300,0,300,300,300,60,"tp:A:P","cg:Z:300M",sep="\t",file=f)
    zsv.save(back,[dict(records=1)],axes=g.AXES,sha256=g.digest(paf))
    r=dict(width=300,band="ge80",reciprocal=1)
    pos=dict(**r,dog="1",cat="A1",dog_start=0,cat_start=0,reverse=1,matches=300,
             dog_paf=1,cat_paf=1,primary=1,unique_maf=1)
    zsv.save(paired,[r],positions=g.write(paired/"positions.tsv",[pos]),back=g.digest(back/"scores.tsv"))
    ledger=g.write(parents/"parents.tsv",[dict(**r,row=0,coherent=1,parent=31)])
    zsv.save(parents,[dict(width=300,band="all",stage="reciprocal",windows=1,unresolved=0,chains=1)],
             axes=g.AXES,paired=g.digest(paired/"scores.tsv"),ledger=ledger)
    receipt=tmp_path/"recount.json"
    rec=dict(cells=48,scores_sha256=g.digest(parents/"scores.tsv"),ledger=ledger)
    receipt.write_text(json.dumps(rec))
    g.run(axes,refs,back,paired,parents,receipt,out)
    assert "_dna" not in (out/"groups.tsv").read_text()
    assert g.verified(out)[1][-1]["groups"]=="1"
    receipt.write_text(json.dumps(dict(rec,ledger="wrong")))
    with pytest.raises(ValueError,match="unverified"):
        g.run(axes,refs,back,paired,parents,receipt,tmp_path/"other")
