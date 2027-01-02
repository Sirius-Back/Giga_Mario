import unittest

from fixed_stop import minima


class StopMargin(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(channel="ctcf_lung",endpoint="level",epoch=i,source_val=.4,test=21-i)
                   for i in range(1,21)]

    def select(self):
        return minima(list(reversed(self.rows)),"ctcf_lung","level")

    def test_tied_earliest(self):
        self.assertEqual(self.select(),dict(best=1,runner_up=2,loss=.4,margin=0.))
        self.rows[16]["source_val"]=.3
        self.assertEqual(self.select()["best"],17)
        self.assertAlmostEqual(self.select()["margin"],.1)

    def test_missing_or_duplicate(self):
        self.rows[1]["epoch"]=1
        with self.assertRaises(ValueError):
            self.select()

    def test_nonfinite(self):
        self.rows[18]["source_val"]=float("nan")
        with self.assertRaises(ValueError):
            self.select()
