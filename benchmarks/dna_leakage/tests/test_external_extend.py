import unittest

import numpy as np
from unittest.mock import patch
from pathlib import Path
from external_extend import verify_overlap, original, missing, check_scan


class OverlapCheck(unittest.TestCase):
    @patch("external_extend.shutil.which",return_value=None)
    @patch.dict("os.environ",{},clear=True)
    def test_worker_without_compiler(self,which):
        check_scan("nt_random")
        with self.assertRaises(RuntimeError):
            check_scan("cad_random")
        with patch.dict("os.environ",{"DNA_SCAN16_DIR":"portable"}):
            with self.assertRaises(ValueError):
                check_scan("cad")
            with patch.dict("os.environ",{"DNA_SCAN16_SHA256":"expected"}), patch("caduceus_cpu.digest",return_value="expected"):
                check_scan("cad_random")

    def test_seed_and_kind(self):
        with patch("external_extend.verified",return_value=({"seed":1559,"random":True},[])):
            self.assertTrue(original(Path("."),"cad_random")["random"])
            with self.assertRaises(ValueError):
                original(Path("."),"cad")
        with patch("external_extend.verified",return_value=({"seed":291,"random":True},[])):
            with self.assertRaises(ValueError):
                original(Path("."),"nt_random")

    def test_pool_difference(self):
        with patch("external_extend.visible",return_value=np.array([1,4])):
            groups={"a":{"pool":[3,1,2]},"b":{"pool":[4,0]}}
            self.assertEqual(missing(groups).tolist(),[0,2,3])

    def test_alignment(self):
        x=np.arange(12.).reshape(3,4)
        self.assertAlmostEqual(verify_overlap(x,x+1e-6),1e-6)
        with self.assertRaises(AssertionError):
            verify_overlap(x,x[::-1])
        with self.assertRaises(ValueError):
            verify_overlap(x,x[:2])
