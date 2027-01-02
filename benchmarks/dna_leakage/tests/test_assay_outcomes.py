import unittest

import numpy as np

from assay_outcomes import outcomes


class Targets(unittest.TestCase):
    def test_quality_order(self):
        tracks={"chip":np.zeros((2,100)),"chip_alt":np.ones((2,100))}
        r=outcomes("chip",[{},{}],tracks)
        np.testing.assert_allclose(r["primary"][0],np.log(2))
        np.testing.assert_allclose(r["primary"][1].sum(1),1)
        self.assertFalse(r["alternate"][1].any())
