from pathlib import Path
import unittest


class SyntaxTests(unittest.TestCase):
    def test_all_modules(self):
        for path in Path(__file__).resolve().parents[1].rglob("*.py"):
            with self.subTest(path=path.name):
                compile(path.read_bytes(),str(path),"exec")
