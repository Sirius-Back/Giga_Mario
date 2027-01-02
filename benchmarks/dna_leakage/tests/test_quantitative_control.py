"""Short numerical positive control for the paired quantitative readouts."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from quantitative_fit import EPOCHS, ROLES, fit

try:
    import torch
    import bpnetlite
except ImportError:
    torch=None


def control():
    """Abstract binary regimes: input composition determines a level and an orientation."""
    rng=np.random.default_rng(154813)
    seq=[]
    roles={}
    labels=[]
    for role in ROLES:
        size=110 if role=="train" else 24
        roles[role]=np.arange(len(seq),len(seq)+size)
        for group in rng.permutation(np.arange(size)%2):
            weights=[.4,.1,.1,.4] if not group else [.1,.4,.4,.1]
            seq.append("".join(rng.choice(list("ACGT"),300,p=weights)))
            labels.append(group)
    assert len(set(seq))==len(seq)
    group=np.array(labels)[:,None]
    level=np.broadcast_to(np.where(group,1.5,.5),(len(seq),8)).copy()
    ends=np.broadcast_to(np.where(group,30,10),level.shape).copy()
    p=np.zeros((*level.shape,60))
    p[:,:,::2]=np.where(group,.95,.05)[:,:,None]/30.
    p[:,:,1::2]=np.where(group,.05,.95)[:,:,None]/30.
    return seq,(level,p,ends),roles


@unittest.skipIf(torch is None,"Run in the pinned BPNet-lite environment")
class PositiveControl(unittest.TestCase):
    def test_learnable_composition_signal(self):
        old=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(1)
        seq,targets,roles=control()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"control"
            trace,picks=fit(seq,targets,roles,"shared","bpnet_lite",15520,out)
            self.assertEqual(len(trace),EPOCHS*16)
            self.assertEqual(len(picks),16)
            with (out/"history.tsv").open() as fh:
                rows=list(csv.DictReader(fh,delimiter="\t"))
            self.assertEqual(len(rows),len(trace))
            for endpoint in ("level","shape"):
                chosen=[r for r in rows if r["endpoint"]==endpoint and
                        int(r["epoch"])==picks[r["channel"]+"_"+endpoint]]
                self.assertEqual(len(chosen),8)
                self.assertGreaterEqual(sum(int(r["pass_skill"]) for r in chosen),6)
                for k in ("val","test","zsv"):
                    loss=np.mean([float(r[k]) for r in chosen])
                    null=np.mean([float(r[k+"_null"]) for r in chosen])
                    self.assertLess(loss,null)
