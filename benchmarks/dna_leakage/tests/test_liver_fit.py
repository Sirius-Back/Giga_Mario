import unittest
import numpy as np
from liver_fit import evaluate,labels,assignment


class Readouts(unittest.TestCase):
    def test_individual_score_includes_disagreement(self):
        y=np.array([[[0.,1.]],[[1.,0.]]])
        loss,auc=evaluate(y,np.array([.5,.5]))
        np.testing.assert_array_equal(loss,[[.25,.25]])
        np.testing.assert_array_equal(auc,[[.5,.5]])
        np.testing.assert_array_equal(evaluate(y,np.array([0.,1.]))[1],[[1.,0.]])
        self.assertTrue(np.isnan(evaluate(np.ones_like(y),np.array([.3,.7]))[1]).all())

    def test_sentinel_and_budget(self):
        data={"mouse_labels":np.full((2,2,2),255),"mouse_pool":[3],"mouse_family":[3]}
        with self.assertRaises(ValueError):
            labels(data,"human",{"val":[0,1]},"all")
        self.assertIsNone(assignment(data,[],"mouse",17,"family",2))
