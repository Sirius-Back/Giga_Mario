import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from nt_transfer import fit, ROLES
from nt_transfer_audit import audit_fit, pair, replay_epochs
from zsv import save

try:
    import torch
except ImportError:
    torch=None


class PairedAudit(unittest.TestCase):
    def test_selects_first_source_minimum_only(self):
        rows=[dict(assay="a",epoch=i,source_val=v,zsv=z)
              for i,(v,z) in enumerate(((.2,.0),(.1,.8),(.1,.2)),1)]
        choices=replay_epochs(rows[::-1],["a"],3)
        self.assertEqual(choices["a","selected"]["epoch"],2)
        self.assertEqual(choices["a","last"]["epoch"],3)
        for bad in (rows[:-1],rows+[rows[1]],rows[:2]+[dict(rows[2],source_val=np.nan)]):
            with self.assertRaises(ValueError):
                replay_epochs(bad,["a"],3)

    def test_report_smaller_gap_with_worse_external_error(self):
        def row(zsv,gap,skill):
            return dict(zsv=zsv,gap=gap,val=zsv-gap,test=.14,vt=1,pass_skill=1,
                        source_val=1-skill,source_val_null=1.)
        data=[row(.13,-.04,.2),row(.15,.01,.2),row(.16,-.02,.16),row(.15,.04,.16)]
        r=pair(*data)
        self.assertAlmostEqual(r["solo_zsv"],-.02)
        self.assertAlmostEqual(r["solo_abs_gap"],.03)
        self.assertAlmostEqual(r["interaction_abs_gap"],.05)
        self.assertEqual(r["usable"],1)
        data[0].update(source_val=.65)
        self.assertEqual(pair(*data)["matched"],0)
        data[0].update(source_val=.8,pass_skill=0)
        r=pair(*data)
        self.assertEqual((r["matched"],r["learned"],r["all_val_test"],r["usable"]),(1,0,1,0))

    @unittest.skipIf(torch is None,"PyTorch unavailable")
    def test_replay_outputs_and_reject_wrong_roles_or_damaged_file(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w=torch.nn.Embedding(10,512)

            def forward(self,ids,attention_mask):
                return SimpleNamespace(last_hidden_state=self.w(ids))

        n=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,n)
        torch.set_num_threads(1)
        torch.manual_seed(125)
        q={k:np.arange(6*i,6*i+6) for i,k in enumerate(ROLES)}
        y=np.tile([[0,1]*4,[1,0]*4],(15,1)).astype(float)
        x=np.random.default_rng(42).integers(10,size=(30,2,51))
        tag=dict(source="mouse",method="family",order=155400,draw=-1,origin="random",tune=0)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/"one"
            rows,meta=fit(Tiny(),x,y,q,"shared",False,"cpu",tag,folder)
            files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
            save(folder,rows,**meta,files=files)
            _,_,out=audit_fit(folder,tag,"shared",q,y,{})
            self.assertEqual(len(out),20)
            with self.assertRaises(AssertionError):
                audit_fit(folder,tag,"shared",dict(q,test=q["test"][::-1]),y,{})
            with self.assertRaises(ValueError):
                audit_fit(folder,tag,"shared",q,1-y,{})
            with (folder/"states.pt").open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError,"Damaged fit"):
                audit_fit(folder,tag,"shared",q,y,{})
