import unittest
from replay_drift import compare,KEY,ROLES


class PlatformReplay(unittest.TestCase):
    def test_require_matched_input_and_count_failures(self):
        r={k:"1" for k in KEY+ROLES+("pass_skill","epoch","gap","test_gap")}
        r.update({k+s:"0.1" for k in ROLES for s in ("_rate","_null")})
        drift=list(compare([r],[dict(r,epoch="2",pass_skill="0",zsv=".75")]))[0]
        self.assertEqual((drift["picks"],drift["gates"],drift["zsv"]),(1,1,.25))
        for bad in ([r,r],[dict(r,network="2")],[dict(r,val_null="0")],[dict(r,zsv="nan")]):
            with self.assertRaises(ValueError):
                list(compare([r],bad))
