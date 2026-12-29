import gzip
import tempfile
from pathlib import Path
import unittest
import numpy as np
from liver_panel import calls,agreement,retained


class LiverInventory(unittest.TestCase):
    def test_components(self):
        rows=[dict(block=b,species="s",chrom="chr1",start=str(i)) for i,b in enumerate("aab")]
        mapped=[dict(r,status="changed" if i==0 else "identical",index=i) for i,r in enumerate(rows)]
        self.assertEqual(retained(rows,mapped),{2})
        with self.assertRaises(ValueError):
            retained(rows,mapped[::-1])

    def test_boundary_and_technical(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"peak.gz"
            with gzip.open(f,"wt") as out:
                out.write("chr2\t300\t302\t4\n")
            _,a=calls(f,[("chr2",i) for i in (0,1,300,302)],4)
            np.testing.assert_array_equal(a,[0,1,1,0])
            self.assertEqual(agreement(a,a),(1.,1.))
            with self.assertRaises(ValueError):
                calls(f,[("chr1",0)],4)
