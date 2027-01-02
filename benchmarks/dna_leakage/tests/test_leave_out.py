import unittest
import numpy as np
from leave_out import omitted, crossfit, nearest_index


class DeleteTests(unittest.TestCase):
    def test_equal_budgets(self):
        fam = np.repeat(np.arange(4),2)
        a,b = [omitted(fam,m) for m in ("row_matched","family")]
        self.assertEqual(a.shape,b.shape)
        self.assertTrue((fam[a[:,0]]!=fam[a[:,1]]).all())
        self.assertTrue((fam[b[:,0]]==fam[b[:,1]]).all())

    def test_deleted_fit_equals_brute_force(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(24,6))
        y=rng.normal(size=(8,5))
        k=x@x[:8].T
        for mode in ("row","row_matched","family"):
            removed=np.tile(omitted(np.repeat(np.arange(4),2),mode),(3,1))
            out=crossfit(k,y,removed,.1)
            for i,omit in enumerate(removed):
                keep=np.delete(np.arange(8),omit)
                fit=np.linalg.solve(k[np.ix_(keep,keep)]+.1*np.eye(len(keep)),y[keep])
                np.testing.assert_allclose(out[i],k[i,keep]@fit,atol=1e-10)
            dist=np.exp(-np.abs(k))
            self.assertFalse((nearest_index(dist,removed)[:,None]==removed).any())

    def test_complete_deletion_example(self):
        from leave_out import experiment
        rows=list(experiment(601))
        self.assertEqual(len(rows),21)
        invalid=[r for r in rows if r["task"]=="invalid_50pct_copy"]
        self.assertEqual(len(invalid),3)
        self.assertTrue(all(.70 < r["zsv"] < .80 for r in invalid))
        self.assertTrue(all(r["kin"]==int(r["mode"]!="family") for r in rows))
