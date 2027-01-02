import unittest
from liver_screen import entry


class LiverScreen(unittest.TestCase):
    def test_age_build_and_unit(self):
        def read(age,rep,assembly="mm9"):
            return entry("GSE243630","sample",dict(
                Sample_geo_accession=["sample"],Sample_series_id=["GSE243630"],
                Sample_characteristics_ch1=["tissue: liver","Sex: male",f"age (months): {age}"],
                Sample_library_strategy=["ATAC-seq"],Sample_organism_ch1=["Mus musculus"],
                Sample_title=[f"m1 Young Rep{rep} ATAC"],Sample_data_processing=["using "+assembly],
                Sample_supplementary_file_1=["peaks.bed.gz"],Sample_supplementary_file_2=["signal.bigWig"]))
        self.assertEqual(read(6,1)["unit"],read(6,2)["unit"])
        self.assertEqual(read(6,1)["candidate"],1)
        self.assertEqual(read(23,1)["candidate"],0)
        with self.assertRaises(ValueError):
            read(6,1,"mm10")
