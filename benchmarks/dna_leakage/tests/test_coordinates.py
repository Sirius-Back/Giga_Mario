import unittest
import numpy as np

from coordinates import corrected


class CoordinateTest(unittest.TestCase):
    def test_insertion_and_deletion(self):
        sites = np.array([0,1,1,0])
        for label,expected in [(np.insert(sites,0,0),[2,3]), (np.delete(sites,0),[0,1])]:
            body = corrected("site_idx = np.flatnonzero(sites)")
            scope = dict(np=np, sites=sites, label=label)
            exec(body,scope)
            self.assertEqual(scope["site_idx"].tolist(),expected)

    def test_version_guard(self):
        with self.assertRaises(ValueError):
            corrected("site_idx = something_else")
