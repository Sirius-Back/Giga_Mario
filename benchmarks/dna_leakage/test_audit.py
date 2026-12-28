import tempfile
import unittest
from pathlib import Path

from audit import allocate, audit, carve, read_assignments, read_panel


class PairedAudit(unittest.TestCase):
    def setUp(self):
        self.pairs = [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")]
        self.records = {i: {"sequence": seq, "role": role}
                        for pair, seq in zip(self.pairs, ["AA", "CC", "GG", "AA"])
                        for i, role in zip(pair, ("original", "mutant"))}
        self.labels = dict(zip("abcdefgh", ["train", "val", "val", "train",
                                             "test", "test", "zsv", "zsv"]))
        self.groups = {i: a for a, b in self.pairs for i in [a, b]}
        self.held = {"g", "h"}

    def check(self, labels):
        return audit((self.records, self.pairs), labels, self.held)

    def test_duplicates_and_partner_counts(self):
        row = self.check(self.labels)
        self.assertEqual(row["exact_in_dev_originals"], 1)
        self.assertEqual(row["val_exposed"], 2)
        self.assertEqual(row["test_exposed"], 0)

    def test_locked_test(self):
        new = carve(self.labels, self.groups, 42)
        self.assertEqual(self.check(new)["val_exposed"], 0)
        self.assertTrue(all(new[i] == self.labels[i] for i in "efgh"))
        with self.assertRaises(ValueError):
            carve(self.labels, self.groups | {"a": "e"}, 42)

    def test_group_integrity_and_permutation(self):
        goals = {"test": 3, "train": 5}
        r = allocate(self.groups, goals, 13)
        self.assertEqual(r, allocate(dict(reversed(list(self.groups.items()))), goals, 13))
        self.assertTrue(all(r[a] == r[b] for a, b in self.pairs))
        with self.assertRaises(ValueError):
            allocate(dict.fromkeys("abcdefgh", "x"), goals, 13)

    def test_incomplete_or_changed_holdout(self):
        for changed in ({"a": "zsv"}, {"z": "train"}, {"a": "unknown"}, {"g": "test"}):
            with self.assertRaises(ValueError):
                self.check(self.labels | changed)
        with self.assertRaises(ValueError):
            self.check({i: r for i, r in self.labels.items() if i != "b"})

    def test_malformed_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "table"
            p.write_text("ID|train_test|fold\na|train|1\na|test|2\n")
            with self.assertRaises(ValueError):
                read_assignments(p)
            p.write_text('{"id":"a","sequence":"AA","role":"original","pair_id":"f"}\n')
            with self.assertRaises(ValueError):
                read_panel(p)
