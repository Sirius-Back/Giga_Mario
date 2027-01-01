import pytest
from assembly_screen import HEADER,inspect


def reports(tmp_path,role="unlocalized-scaffold",chrom="A1"):
    a,s=tmp_path/"a",tmp_path/"s"
    a.write_text("# GenBank assembly accession: GCA_1.1\n"+
                 f"id\t{role}\t{chrom}\tChromosome\tseq.2\t=\tref\tunit\t100\tna\n")
    s.write_text('##[["FCS genome report",2,1],{}]\n'+"\t".join(HEADER)+"\n"+
                 "seq.2\t1\t100\t100\tREVIEW\ttype\t0\t-\n")
    return a,s


def test_unlocalized_scaffold_keeps_its_own_axis(tmp_path):
    a,s=reports(tmp_path)
    axes={"seq.2":dict(autosome="0",bases="100",in_maf="1")}
    r=inspect(a,s,"GCA_1.1",axes)
    assert r["unlocalized"]==r["review"]==r["in_maf"]==1
    axes["seq.2"]["autosome"]="1"
    with pytest.raises(ValueError,match="axis"):inspect(a,s,"GCA_1.1",axes)


def test_autosomal_flag_or_wrong_assembly_stops_admission(tmp_path):
    a,s=reports(tmp_path,"assembled-molecule")
    with pytest.raises(ValueError,match="autosomal"):inspect(a,s,"GCA_1.1")
    with pytest.raises(ValueError,match="accession"):inspect(a,s,"GCA_1.2")


def test_y_intervals_do_not_count_as_separate_sequences(tmp_path):
    a,s=reports(tmp_path,"assembled-molecule","Y")
    s.write_text(s.read_text().replace("1\t100\t100","1\t50\t100")+
                 "seq.2\t51\t100\t100\tFIX\ttype\t0\t-\n")
    r=inspect(a,s,"GCA_1.1")
    assert r["sex_chromosome"]==r["intervals"]==2 and r["sequences"]==1
    s.write_text(s.read_text().replace("51\t100","51\t101"))
    with pytest.raises(ValueError,match="interval"):inspect(a,s,"GCA_1.1")


def test_only_mitochondrial_refseq_only_rows_can_be_skipped(tmp_path):
    a,s=reports(tmp_path)
    a.write_text(a.read_text()+"MT\tassembled-molecule\tMT\tMitochondrion\tna\t<>\tref\tnon-nuclear\t100\tchrM\n")
    assert inspect(a,s,"GCA_1.1")["sequences"]==1
    a.write_text(a.read_text().replace("Mitochondrion","Chromosome"))
    with pytest.raises(ValueError,match="nuclear"):inspect(a,s,"GCA_1.1")
