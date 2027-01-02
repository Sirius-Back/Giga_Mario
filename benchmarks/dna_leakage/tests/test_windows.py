import unittest
from collections import Counter
from windows import split_pair, Components


class TestWindows(unittest.TestCase):
    def test_components(self):
        c = Components(["a","b","c"])
        c.link("c","b")
        c.link("a","b")
        self.assertEqual(c.find("c"), "a")

    def test_matched(self):
        g = {str(i):i//2 for i in range(1000)}
        arms, _ = split_pair(g, 42)
        a,b = arms.values()
        self.assertEqual(Counter(a.values()), Counter(b.values()))
        self.assertEqual({i for i in a if a[i]=="zsv"}, {i for i in b if b[i]=="zsv"})
        self.assertEqual(len({(g[i], b[i]) for i in b}), 500)
        with self.assertRaises(ValueError):
            split_pair(dict.fromkeys(g,"same"), 42)
