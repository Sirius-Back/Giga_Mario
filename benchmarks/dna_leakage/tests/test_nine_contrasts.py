import unittest

from nine_contrasts import reduce_pairs


class Paired(unittest.TestCase):
    def test_equal_panel_weight(self):
        rows=[dict(panel=p,seed=s,method=m,test_kin=0,val_kin=0,test_n=1,val_n=1,
                   gap=0,zsv=.5,gc3_ridge_zsv=0,gc3_ridge_gap=(p-1)*m,
                   status="ok" if not (p and s and m) else "failed")
              for p in range(2) for s in range(2) for m in range(2)]
        q=list(reduce_pairs(rows,1,0))[-1]
        self.assertEqual(q["matched"],3)
        self.assertEqual(q["reduction"],.5)
        with self.assertRaises(ValueError):
            list(reduce_pairs(rows[:-1],1,0))
