import unittest

from expanded import crossings
from windows import Components


class ExpandedTests(unittest.TestCase):
    def test_bridges(self):
        graph=Components(["a","b","worm"])
        rows=[dict(panel=0,external=i,gene=gene) for i,gene in enumerate(["a.2","b.3"])]
        self.assertFalse(crossings(rows,graph))
        graph.link("a","worm")
        graph.link("b","worm")
        self.assertEqual(crossings(rows,graph),{"assay_0":1})
        rows[1]["panel"]=1
        self.assertFalse(crossings(rows,graph))
