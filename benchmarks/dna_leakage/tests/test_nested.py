import unittest

from nested import subsample


class Nested(unittest.TestCase):
    def test_partitions(self):
        rows = [dict(kind=t, panel=j, external=int(i<2), family=(t,j,i))
                for t in ("ortholog","paralog") for j in range(5) for i in range(10) for _ in range(2)]
        result = subsample(rows,5)
        self.assertEqual(len(result),100)
        self.assertEqual(sum(r["external"] for r in result),20)
        self.assertEqual(result,subsample(rows,5))
        with self.assertRaises(ValueError):
            subsample(rows[:-1],5)
