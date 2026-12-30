import unittest

from rodent_primate_runs import reconcile


class RunInventory(unittest.TestCase):
    def setUp(self):
        self.samples={"e":dict(gsm="g",biosample="b",species="s",assembly="a",sex="F",age="12 years")}
        self.ena=[dict(experiment_accession="e",run_accession=str(j),read_count="4",base_count="408",
                       library_layout="PAIRED",sample_accession="b",instrument_model="Illumina NovaSeq 6000",
                       scientific_name="s",fastq_md5=f"{2*j:032x};{2*j+1:032x}") for j in range(3)]
        self.sra=[dict(Run=str(j),Experiment="e",BioSample="b",SampleName="g",LibraryStrategy="ATAC-seq",
                       LibraryLayout="PAIRED",Model="Illumina NovaSeq 6000",ScientificName="s",
                       BioProject="PRJNA670507",spots="4",spots_with_mates="4",bases="408",avgLength="102")
                  for j in range(3)]

    def test_runs_are_not_animals(self):
        one,=reconcile(self.samples,self.ena,self.sra[::-1])
        self.assertEqual((one["runs"],one["pairs"],one["mean_bases_per_pair"]),(3,12,102))

    def test_alias_or_repeat(self):
        self.ena[1]["fastq_md5"]=self.ena[0]["fastq_md5"]
        with self.assertRaises(ValueError):
            reconcile(self.samples,self.ena,self.sra)

    def test_disagree_or_orphaned(self):
        with self.assertRaises(ValueError):
            reconcile(self.samples,self.ena[:2],self.sra)
        self.sra[0]["spots_with_mates"]="3"
        with self.assertRaises(ValueError):
            reconcile(self.samples,self.ena,self.sra)
