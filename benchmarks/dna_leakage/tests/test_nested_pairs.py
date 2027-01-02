import unittest

from nested_pairs import nested


class Compatible(unittest.TestCase):
    def test_roles(self):
        rows=[dict(family=i,external=int(i<9)) for i in range(45) for _ in range(2)]
        q=nested(rows)
        self.assertEqual(len(q),80)
        self.assertEqual(sum(r["external"] for r in q),16)
        with self.assertRaises(ValueError):
            nested(rows[2:])
