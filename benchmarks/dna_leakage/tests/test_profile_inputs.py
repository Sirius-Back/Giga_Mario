import unittest
from profile_inputs import position, alignments, acquire
from pathlib import Path


class ProfileSources(unittest.TestCase):
    def test_strands_half_open_and_minus(self):
        self.assertEqual(position(10,25,False,10,False),(0,0))
        self.assertEqual(position(10,25,True,10,True),(285,0))
        self.assertEqual(position(309,314,False,10,True),(0,1))
        self.assertEqual(position(302,310,True,10,False),(299,1))
        self.assertIsNone(position(309,311,True,10,False))
        self.assertIsNone(position(9,13,False,10,True))

    def test_reject_incomplete_replicates(self):
        t=dict(species="human",experiment="A",file="B",md5="digest")
        peak=dict(accession="B",md5sum="digest",assembly="GRCh38",status="released",
                  biological_replicates=[1],derived_from=[])
        with self.assertRaises(ValueError):
            list(alignments(t,dict(accession="A",files=[peak])))

    def test_reject_arbitrary_urls(self):
        with self.assertRaises(ValueError):
            acquire(dict(file="ENCFF001AAA",url="https://example.org/a.bam"),Path("not_created.bam"))
