import pytest

from liver_donors import read, runs


def test_read_index_is_not_another_donor(tmp_path):
    p=tmp_path/"sdrf"
    names=["Source Name","Assay Name","Comment[BioSD_SAMPLE]","Comment[ENA_EXPERIMENT]",
           "Comment[technical replicate group]","Characteristics[individual]",
           "Characteristics[sex]","Characteristics[organism]","Comment[ENA_SAMPLE]",
           "Characteristics[organism part]","Characteristics[developmental stage]",
           "Derived Array Data File","Derived Array Data File","Comment[ENA_RUN]",
           "Comment[READ_INDEX]","Comment[READ_TYPE]"]
    p.write_text("\t".join(names)+"\n"+"".join("\t".join(["a"]*11+["file1","file2","run",idx,kind])+"\n"
                 for idx,kind in [("read1","paired"),("read2","paired"),("index1","cell_barcode")]))
    rows=read(p)
    (run,r),=runs(rows)
    assert run=="run" and (r["processed0"],r["processed1"])==("file1","file2")
    with pytest.raises(ValueError):
        list(runs(rows[:2]))
    rows[2]["Characteristics[individual]"]="b"
    with pytest.raises(ValueError):
        list(runs(rows))
