import unittest

from frozen_tissue import NT


class Pins(unittest.TestCase):
    def test_exact(self):
        for v in NT.values():
            self.assertRegex(v,"^[0-9a-f]{64}$")
