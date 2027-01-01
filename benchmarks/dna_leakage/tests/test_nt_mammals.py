import pytest
from nt_mammals import snapshot,refseq


def test_original_names_follow_ids_in_reordered_lists():
    old=[f"GCF_{j}.1" for j in range(104)]
    urls=["https://ftp.ncbi.nlm.nih.gov/genomes/refseq/"+
          ("vertebrate_mammalian" if k<3 else "vertebrate_other")+f"/name_{k}/v/{key}_genomic.fna.gz"
          for k,key in enumerate(old)]
    urls[-1]=urls[-1].replace("/v/","/all_assembly_versions/suppressed/")+"/"
    new=old[3:]+[old[0],old[1]]
    rows=list(snapshot(old,urls,new,[(old[1],"query","GCA_1.2"),("GCF_1.2","other","GCA_2.1")]))
    assert [r["name"] for r in rows]==["name_0","name_1","name_2","query","other"]
    assert [r["role"] for r in rows]==["test","test","absent","test","absent"]
    assert all(r["checkpoint_use"]=="unknown" for r in rows)
    with pytest.raises(ValueError):list(snapshot(old,urls,new+["GCF_2.2"],[]))


def test_refseq_and_genbank_versions_can_differ():
    report="# GenBank assembly accession: GCA_000181335.4\n# RefSeq assembly accession: GCF_000181335.3\n"
    assert refseq(report,"GCA_000181335.4")=="GCF_000181335.3"
    with pytest.raises(ValueError):refseq(report,"GCA_000181335.3")
    with pytest.raises(ValueError):refseq(report.replace("335.3","335"),"GCA_000181335.4")
