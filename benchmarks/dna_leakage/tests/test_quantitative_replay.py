from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import quantitative_grid as grid
from intervention import verified
from quantitative_fit import ROLES, fit
from quantitative_replay import ENDPOINTS, CHANNELS, replay, replay_tag, run, selection, validate_summary, SUMMARY

try:
    import torch
except ImportError:
    torch=None

try:
    import bpnetlite
except ImportError:
    bpnetlite=None


class CheckpointTests(unittest.TestCase):
    def test_assignment_metadata_is_preserved_and_checked(self):
        tag=dict(train_n=3,unique_train=2,method="family")
        out=replay_tag(tag,[4,4,5])
        self.assertEqual(out,dict(assigned_train_n=3,unique_train=2,method="family"))
        self.assertEqual(tag["train_n"],3)
        for train in ([4,5],[4,5,6]):
            with self.assertRaisesRegex(ValueError,"multiplicity"):
                replay_tag(tag,train)

    def test_select_by_source_or_explicitly_missing(self):
        rows=[dict(channel=CHANNELS[0],epoch=k,endpoint=e,source_val=v,zsv=z)
              for k,(v,z) in enumerate(((.3,.1),(.2,.8),(.2,.2)),1) for e in ENDPOINTS]
        for r in rows:
            if r["endpoint"]=="shape":
                r["source_val"]=np.nan
        _,picks=selection(rows[::-1],[0],3)
        self.assertEqual(picks,{CHANNELS[0]+"_level":2})
        for bad in (rows[1:],rows+[rows[0]]):
            with self.assertRaises(ValueError):
                selection(bad,[0],3)

    def test_same_epoch_two_stages_one_summary(self):
        rec=dict(mode="atac",channel=CHANNELS[0],endpoint="level",epoch=20,available=1,
                 **{k:0 for k in SUMMARY})
        records=[dict(rec,stage=s) for s in ("selected","last")]
        summary=dict(rec,selected=1,last=1,selected_available=1)
        validate_summary([summary],records,{},{})
        for bad in ([summary]*2,[dict(summary,selected=0)],[dict(summary,zsv=.7)]):
            with self.assertRaises(ValueError):
                validate_summary(bad,records,{},{})


@unittest.skipIf(torch is None,"PyTorch unavailable")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        self.addCleanup(torch.use_deterministic_algorithms,torch.are_deterministic_algorithms_enabled())
        torch.set_num_threads(1)
        rng=np.random.default_rng(42)
        self.seq=["".join(rng.choice(list("ACGT"),300)) for _ in range(30)]
        self.q={k:np.arange(6*i,6*i+6) for i,k in enumerate(ROLES)}
        self.q["train"][0]=self.q["train"][1]
        n=rng.integers(1,32,(30,8))
        n[self.q["source_val"],0]=0
        n[self.q["train"][0],0]=0  # Repeated, so this removes two covered observations.
        self.targets=(np.log1p(n),np.eye(60)[rng.integers(60,size=(30,8))]*(n[:,:,None]>0),n)
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"cell"

    def test_cell_replay_missing_shape_and_digest(self):
        tag=dict(slot=0,draw=-1,order=155400,seed=15520,source="mouse",method="family",
                 assignment="fixture",train_n=6,unique_train=5,strata=0,singletons=0,
                 source_val_kin=0,val_kin=0,test_kin=0,zsv_kin=0)
        cohort=([dict(dna=s) for s in self.seq],None,None,None,"ref")
        out=self.path.parent/"replay"
        with patch.object(grid,"locked",return_value=cohort), \
             patch.object(grid,"plan",return_value=[(tag,self.q)]), \
             patch.object(grid,"panel",return_value=(self.targets,"targets")):
            grid.run(None,None,None,self.path,targets=self.path,arch="gc_cpg",slot=0,
                     source="mouse",method="family")
            run(None,None,None,self.path,self.path,out)
            meta,records=verified(out)
            self.assertEqual(meta["fit_scores"],verified(self.path)[0]["scores_sha256"])
            self.assertEqual(len(records),64)
            self.assertEqual({(r["assigned_train_n"],r["unique_train"]) for r in records},{("6","5")})
            for r in records:
                expected="4" if r["endpoint"]=="shape" and r["channel"]==CHANNELS[0] else "6"
                self.assertEqual(r["train_n"],expected if r["available"]=="1" else "")
            missing=[r for r in records if r["available"]=="0"]
            self.assertEqual(len(missing),2)
            for r in missing:
                self.assertEqual((r["channel"],r["stage"],r["endpoint"],r["epoch"],r["zsv"],r["pass_skill"]),
                                 (CHANNELS[0],"selected","shape","","","0"))
            with (self.path/"shared"/"states.pt").open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError,"Changed state"):
                run(None,None,None,self.path,self.path,out.parent/"other")

    @unittest.skipIf(bpnetlite is None,"BPNet-lite unavailable")
    def test_replay_weights_and_reject_swapped_forecast(self):
        args=(self.seq,self.targets,self.q,"shared","bpnet_lite",15520)
        fit(*args,self.path,epochs=2,batch=3)
        rows=replay(self.path,*args,epochs=2,batch=3)
        self.assertEqual(len(rows),32)
        path=self.path/"predictions.npz"
        with np.load(path) as f:
            data=dict(f)
        data[CHANNELS[0]+"_level_selected"]+=1
        np.savez_compressed(path,**data)
        with self.assertRaises(AssertionError):
            replay(self.path,*args,epochs=2,batch=3)
