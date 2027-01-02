from pathlib import Path
import tempfile
import unittest

from calibrate import panel


class Calibration(unittest.TestCase):
    def test_fixed(self):
        with tempfile.TemporaryDirectory() as d:
            rows=list(panel(21,Path(d),32))
            self.assertEqual(len(rows),54)
            for r in rows:
                self.assertEqual(r["zsv_kin"],0)
                self.assertEqual(r["val_kin"],16 if r["arm"]=="present" else 0)
                if r["task"] in ("site_rule","seq_rc") and r["model"]=="lookup":
                    self.assertEqual(r["zsv"],1)
                    self.assertEqual(r["gap"],0)
