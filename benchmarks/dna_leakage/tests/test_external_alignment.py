import unittest

from external_alignment import screen


class Thresholds(unittest.TestCase):
    def test_inclusive(self):
        self.assertTrue(screen(90,150))
        self.assertTrue(screen(80,240))
        self.assertFalse(screen(89,239))
        self.assertFalse(screen(99,149))
