import unittest

from confirm_choice import SEEDS


class Fresh(unittest.TestCase):
    def test_seed_lock(self):
        self.assertEqual(len(set(SEEDS)),20)
        self.assertFalse(set(SEEDS).intersection(range(14830,14850)))
        self.assertEqual((min(SEEDS),max(SEEDS)),(15050,15069))
