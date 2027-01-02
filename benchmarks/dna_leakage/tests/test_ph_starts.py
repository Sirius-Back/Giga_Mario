import unittest

from ph_starts import HEAD, INITIAL, ORDER, grid, verify_model


class FrozenPH(unittest.TestCase):
    def test_full_cross_and_reuse(self):
        for sp,assay in (("mouse","atac"),("human","ctcf")):
            runs=list(grid(sp))
            self.assertEqual(len(runs),48)
            self.assertEqual(len({r[-1] for r in runs}),48)
            self.assertEqual(len({r[:4] for r in runs}),48)
            self.assertEqual(sum(r[-2] for r in runs),8)
            for enc,head,arm,mode,origin,reuse,name in runs:
                self.assertIn(mode,(assay,"shared"))
                self.assertEqual(reuse,head==HEAD and enc in (None,INITIAL))
                self.assertEqual(enc is None,origin=="pretrained")

    def test_wrong_seed_or_order(self):
        meta=dict(experiment=1712,encoder_start=42,head_start=10,assignment="a",start_encoder="w",
                  final_encoder="w",order_sha256=ORDER,updates=440,backbone_parameters=0,
                  supervised_parameters=66696)
        args=({"assignment":"a"},42,10,"w")
        verify_model(meta,*args)
        for k in ("order_sha256","encoder_start","head_start","assignment","final_encoder","updates"):
            with self.assertRaises(ValueError):
                verify_model(dict(meta,**{k:"changed"}),*args)
