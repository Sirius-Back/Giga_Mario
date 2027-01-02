import unittest
from unittest.mock import patch

import numpy as np

from external_controls import experiment
from external_nulls import audit, nulls


class NullComparison(unittest.TestCase):
    def test_featureless_references(self):
        y=np.eye(2)[[[1,0],[1,1],[0,0]]]
        a,b,c=nulls(y,2,[0,1])
        np.testing.assert_array_equal(a,[[0.,1.],[.5,.5]])
        np.testing.assert_array_equal(b,[.25,.75])
        np.testing.assert_array_equal(c,[.5,.5])
        self.assertEqual(nulls(np.arange(3),None,[0,1]),(.5,.5,0.))

    def test_original_gate_is_reproduced(self):
        rows=[{k:str(v) for k,v in r.items()} for r in experiment(165400)]
        with patch("external_nulls.SEEDS",[165400]):
            records=list(audit(rows))
            self.assertEqual(len(records),48)
            for r in records:
                if r["reference"]=="known" and r["task"]!="seq2expression":
                    self.assertEqual(r["null_zsv"],.75 if r["task"]=="seq2seq" else .25)
            bad=next(r for r in rows if r["signal"]=="family" and r["external"]=="clean")
            bad["learned"]=str(1-int(bad["learned"]))
            with self.assertRaises(ValueError):
                list(audit(rows))
