import unittest

from copies import experiment


class Copies(unittest.TestCase):
    def test_exact_exposure(self):
        results=list(experiment(801))
        self.assertEqual(len(results),10)
        for row in results:
            self.assertEqual(row["zsv_kin"],0)
            self.assertEqual(row["val_exact_rc"],round(128*row["exposure"]))
            if row["task"]=="base":
                self.assertEqual(row["gap"],0)
        self.assertEqual(results[-2]["val"],1)
