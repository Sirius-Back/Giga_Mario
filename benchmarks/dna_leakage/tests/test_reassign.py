import unittest

from reassign import canonical


class Labels(unittest.TestCase):
    def test_invariant_to_component_names(self):
        labels = canonical(["b","a","b","z"])
        self.assertEqual(labels, {0:0,1:1,2:0,3:3})
        self.assertEqual(labels, canonical([9,17,9,3]))
