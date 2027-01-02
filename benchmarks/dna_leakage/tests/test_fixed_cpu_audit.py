import unittest

import numpy as np

from fixed_cpu_audit import EPOCHS, METRICS, ROLES, compare, difference


def example(epoch=2,increment=0.):
    idx={}
    for i in range(1,EPOCHS+1):
        row={k:str(.01*i+increment) for k in METRICS}
        for role in ROLES:
            row[role+"_pass"]="1"
            row[role+"_n"]="1"
            row[role+"_null"]="1"
        row["pass_skill"]="1"
        idx["atac_liver","level",i]=row
    name="atac_liver_level"
    arrays={k:np.array([j]) for j,k in enumerate(ROLES)}
    arrays.update(ids=np.arange(5))
    for stage in ("selected","last"):
        arrays[name+"_"+stage]=np.full(5,.25+increment)
    return idx,{name:epoch},arrays,"same"


class FixedCPU(unittest.TestCase):
    def test_equal_and_unequal_stops(self):
        a,b=list(compare(example(),example(3,.001),"same"))
        self.assertEqual((a["changed_epoch"],b["changed_epoch"]),(1,0))
        self.assertAlmostEqual(a["prediction_max"],.001)
        self.assertAlmostEqual(a["max_loss_at_equal_epoch"],.001)
        self.assertAlmostEqual(a["delta_zsv"],.011)
        self.assertAlmostEqual(b["delta_zsv"],.001)

    def test_crossed_assignment(self):
        with self.assertRaises(ValueError):
            list(compare(example(),example(),"different"))
        invalid=example()
        invalid[0]["atac_liver","level",1]["test_null"]="0"
        with self.assertRaises(ValueError):
            list(compare(example(),invalid,"same"))

    def test_predictions(self):
        for y in [np.array([np.nan]),np.zeros(2),np.empty(0),np.zeros(1,dtype=int)]:
            with self.assertRaises(ValueError):
                difference(np.zeros(1),y)
