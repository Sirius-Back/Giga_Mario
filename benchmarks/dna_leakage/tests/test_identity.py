import unittest

from identity import label,pairs


class Identity(unittest.TestCase):
    def test_bins(self):
        self.assertEqual([label(x) for x in (0,30,50,70,90,100)],
                         ["<30","30-50","50-70","70-90","90+","90+"])
        with self.assertRaises(ValueError):
            label(float("nan"))

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            list(pairs([dict(family="x",min_identity=x) for x in ("30","40")]))
