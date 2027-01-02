import unittest

from caduceus_cpu import tokens,WEIGHTS


class Cad(unittest.TestCase):
    def test_map(self):
        self.assertEqual(tokens("ACGT"),[7,8,9,10])
        with self.assertRaises(ValueError):
            tokens("N")
        self.assertRegex(WEIGHTS,"^[0-9a-f]{64}$")
