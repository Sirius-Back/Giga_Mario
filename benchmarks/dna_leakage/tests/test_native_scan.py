from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from caduceus_cpu import compiled


@unittest.skipUnless(sys.platform=="linux" and shutil.which("g++"),"Linux compiler required")
class Scan(unittest.TestCase):
    def test_scan_layout(self):
        try:
            import torch
            from transformers.models.mamba.modeling_mamba import MambaConfig,MambaMixer
        except ImportError:
            self.skipTest("Mamba reference unavailable")
        from caduceus_cpu import apply as fast
        torch.manual_seed(1565)
        with tempfile.TemporaryDirectory() as d, torch.inference_mode():
            fn=compiled(Path(d))
            model=MambaMixer(MambaConfig(hidden_size=256,time_step_rank=16,state_size=16),0).eval()
            x=torch.randn(2,31,256)
            torch.testing.assert_close(fast(model,x,fn),model(x),rtol=3e-5,atol=3e-5)
