from itertools import product
import unittest

from refit_ledger import ARMS, SLOTS, SOURCES, allocation_rows, verify_series


class CrossSeries(unittest.TestCase):
    def test_order_and_multiplicity(self):
        tag=dict(source="human",method="family",assignment="A",seed=6,unique_train=340,train_n=550)
        tags={("human","family"):tag}
        row={k:str(v) for k,v in tag.items()}
        allocation_rows([row],tags)
        for key in tag:
            with self.assertRaises(ValueError):
                allocation_rows([dict(row,**{key:"other"})],tags)

    def test_complete_series(self):
        rows=[dict(slot=i,source=sp,method=arm,seed=i,start_head=i,start_encoder="a",
                   nt=i,nt_common=i,contrasts=i,common=i) for i,sp,arm in product(SLOTS,SOURCES,ARMS)]
        verify_series(rows)
        for panel in (rows[:-1],rows+[rows[0]],rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError):
                verify_series(panel)
        for field in ("seed","start_head","start_encoder","nt","nt_common","contrasts","common"):
            for value in (9,21):
                with self.assertRaises(ValueError):
                    verify_series([dict(rows[0],**{field:value}),*rows[1:]])
        with self.assertRaises(ValueError):
            verify_series([dict(r,seed=20) if r["slot"]==21 else r for r in rows])
