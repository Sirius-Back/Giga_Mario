from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nt_corpus import accessions, audit, contained, placements, split, WIDTH


class Sequence(str):
    @property
    def seq(self):
        return self


class PretrainingInventory(unittest.TestCase):
    def test_literal_tail_slices(self):
        for n in (813,850):
            expected=["train"]*(n-100)+["validation"]*50+["test"]*50
            self.assertEqual([split(n,i) for i in range(1,n+1)],expected)
        for n,i in ((813,754),(813,755),(850,781),(850,784)):
            self.assertEqual(split(n,i),"validation")
        for i in (0,851):
            with self.assertRaises(ValueError):
                split(850,i)

    def test_versioned_accession_required(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"list"
            f.write_text("/GCF_100.7/GCF_100.7_x\n/GCF_100.8\n")
            self.assertEqual(accessions(f),["GCF_100.7","GCF_100.8"])
            for data in ("GCF_100","GCF_100.1/GCF_100.2","GCF_100.1\nGCF_100.1"):
                f.write_text(data)
                with self.assertRaises(ValueError):
                    accessions(f)

    def test_chunk_is_not_the_union(self):
        for stride in (6000,12000):
            length=3*stride+425
            for x in (0,stride-100,stride-99,stride-1,stride,3*stride-100,3*stride-99,3*stride):
                expected=any(i*stride<=x and x+WIDTH<=(i+1)*stride+200 for i in range(3))
                self.assertEqual(contained(x,length,stride),expected)
            self.assertFalse(contained(0,stride+199,stride))
            self.assertTrue(contained(0,stride+200,stride))

    def test_projection_requires_full_block(self):
        left=(30,400,"chrX",530,900)
        right=(400,990,"chrX",1500,910)
        self.assertEqual(placements([left,right],100),{("chrX",600,False)})
        self.assertEqual(placements([left,right],101),set())
        self.assertEqual(placements([left,right],409),{("chrX",1191,True)})

    def test_ref_match_and_split_membership_are_distinct(self):
        row=dict(species="mouse",chrom="chr1",start=30,strand="-",dna="T"*WIDTH)
        old={"chr1":Sequence("A"*13000)}
        new={"chr1":Sequence("T"*13000)}
        refs=dict(mm10=(old,{"chr1"}),mm39=(new,{"chr1"}))
        rev=(0,1000,"chr1",1000,0)
        fwd=(0,1000,"chr1",0,1000)
        def obtain(*blocks):
            return audit(row,refs,{"chr1":blocks})
        self.assertEqual(obtain()["status"],"unmapped")
        self.assertEqual(obtain(rev,fwd)["status"],"ambiguous")
        self.assertEqual(obtain(fwd)["status"],"different")
        self.assertEqual(obtain(rev)["status"],"exact")
        self.assertEqual(obtain(rev)["exact_12000"],1)
        self.assertEqual(obtain((0,1000,"other",0,1000))["status"],"nonprimary")
        row["dna"]="C"*WIDTH
        with self.assertRaises(ValueError):
            obtain(rev)
