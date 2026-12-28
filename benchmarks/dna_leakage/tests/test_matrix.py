import unittest

import numpy as np

from matrix import predict, targets
from stress import draw


class SharedTasks(unittest.TestCase):
    def test_learnable_controls_and_isolation(self):
        x,y,f = draw(12,.4,50)
        labels = targets(x,y,f,12)
        tr = np.arange(60)
        weights = np.zeros((len(x),len(tr)))
        nn = np.zeros(len(x),dtype=int)
        for task,(v,k) in labels.items():
            est = dict(predict(x,v,k,tr,nn,weights))
            changed = v.copy()
            changed[len(tr):] = 0
            for name,p in predict(x,changed,k,tr,nn,weights):
                np.testing.assert_array_equal(p,est[name])
            if task in ("seq2seq_rc","seq2site_A","seq2expression_gc"):
                np.testing.assert_allclose(est["lookup" if k else "gc_ols"],v,atol=1e-12)
        self.assertEqual(len(labels),6)
        self.assertEqual(set(labels["seq2function_proxy"][0]),{0,1})
