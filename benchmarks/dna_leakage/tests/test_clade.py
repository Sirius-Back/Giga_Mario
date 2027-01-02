import unittest

from clade import validate


class CladeTests(unittest.TestCase):
    def test_partial(self):
        rows=[dict(kind="paralog",panel=j,gene=(i,j,k),family=(i,j),external=int(i<5))
              for j in range(5) for i in range(25) for k in range(2)]
        self.assertEqual(len(list(validate(rows))),5)
        rows[0]["external"]=0
        with self.assertRaises(ValueError):
            list(validate(rows))
