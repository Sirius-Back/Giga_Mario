import unittest
from atac_inventory import candidate,qualifying_files,screen


class Inventory(unittest.TestCase):
    def test_require_all_samples_and_unique_replicates(self):
        def rep(stage):
            return dict(library=dict(biosample=dict(life_stage=stage,organism=dict(scientific_name="Mus musculus"))))
        r=dict(biosample_ontology=dict(classification="tissue"),replicates=[rep("adult"),rep("embryonic")])
        self.assertIsNone(candidate(r,"tissue"))
        r["replicates"]=[rep("adult")]
        self.assertEqual(candidate(r,"tissue"),"Mus musculus")
        f=dict(accession="f",status="released",assembly="mm10",output_type="IDR thresholded peaks",
               file_format_type="narrowPeak",biological_replicates=[1,2])
        r["files"]=[f,dict(f,biological_replicates=[1,1]),dict(f,audit={"ERROR":[{}]}),dict(f,assembly="mm39")]
        self.assertEqual(qualifying_files(r,"Mus musculus"),["f"])
        with self.assertRaises(ValueError):
            screen({"@graph":[],"total":1},{})
