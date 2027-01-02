import unittest

import numpy as np

from k562_train import evaluate,flatten,js,ROLES


class AssayMetrics(unittest.TestCase):
    def test_js(self):
        a,b=np.eye(2),np.eye(2)[::-1]
        self.assertAlmostEqual(js(a,b),np.log(2))
        self.assertAlmostEqual(js(a,a),0)

    def test_validation(self):
        q=np.repeat(ROLES,2)
        y=np.arange(8,dtype=float)
        p=y.copy()
        p[-2:]+=1
        result,=flatten(evaluate({"primary":(y,None)},q,p,None))
        self.assertEqual(result["gap"],1)
        self.assertAlmostEqual(result["zsv_null"],36.25)
