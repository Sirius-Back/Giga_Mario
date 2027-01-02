import unittest

from rodent_primate_metadata import KEEP, individual, verify


class LiverMetadata(unittest.TestCase):
    def test_pseudo_replicates_are_not_individuals(self):
        tail=".bfilt.narrowPeak.gz"
        blocked=["a.pooled"+tail,"a.idr.optimal_peak"+tail,"a.bigwig","b.optimal_peak.narrowPeak.gz"]
        self.assertEqual(individual(blocked),"")
        self.assertEqual(individual(blocked+["a"+tail]),"a"+tail)
        with self.assertRaises(ValueError):
            individual(["a"+tail,"b"+tail])

    def test_prior_and_repeated_accessions(self):
        rows=[dict(gsm=k,biosample=i,experiment=i,sex="MF"[i%2],individual=k,
                   assembly="rn6" if i<2 else "rheMac8",status="candidate" if i<4 else "excluded")
              for i,k in enumerate(sorted(KEEP)+["A","B","C"])]
        verify(rows,set())
        with self.assertRaises(ValueError):
            verify(rows,KEEP)
        rows[1]["biosample"]=rows[0]["biosample"]
        with self.assertRaises(ValueError):
            verify(rows,set())
