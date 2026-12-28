import subprocess
import sys
import unittest
from pathlib import Path

from registry import RUNS, MODELS, PLANNED


class Registry(unittest.TestCase):
    def test_contract(self):
        path = Path(__file__).resolve().parents[1]
        self.assertEqual(set(MODELS),{m for r in RUNS.values() for m in r.models})
        self.assertTrue(set(PLANNED["models"]).isdisjoint(MODELS))
        for name,r in RUNS.items():
            self.assertTrue((path/(name+".py")).is_file())
            self.assertTrue(all(r))
        lines = subprocess.check_output([sys.executable,str(path/"registry.py"),"--list"],text=True)
        self.assertEqual(len(lines.splitlines()),len(RUNS))
