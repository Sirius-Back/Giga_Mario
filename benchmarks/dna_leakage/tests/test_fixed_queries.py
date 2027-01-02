import tempfile
import unittest
from pathlib import Path

import numpy as np

from fixed_queries import DRAWS, resample_fixed
from quantitative_fit import fit
from .test_quantitative_fit import fixture, torch


class FixedQueries(unittest.TestCase):
    def setUp(self):
        self.blocks=np.array(list(range(24))+[1])
        q=dict(train=np.arange(12),source_val=[12],val=[13],test=[14],zsv=[15])
        self.base={"A":q,"B":dict(q,train=np.arange(2,12),test=[24])}

    def test_fixed_cross_direction(self):
        samples=[]
        for i in DRAWS:
            q=resample_fixed(self.blocks,self.base,i)
            for k,ref in self.base.items():
                self.assertEqual(len(q[k]["train"]),len(ref["train"]))
                for r in ("source_val","val","test","zsv"):
                    np.testing.assert_array_equal(q[k][r],ref[r])
            self.assertEqual(list(q["A"]["train"]).count(1),1)
            np.testing.assert_array_equal(q["A"]["train"][2:],q["B"]["train"])
            samples.append(tuple(q["A"]["train"]))
        self.assertEqual(samples[0],tuple(range(12)))
        self.assertGreater(len(set(samples)),1)

    def test_forbid_repeats_in_reference(self):
        self.base["A"]["train"]=[1,24]
        with self.assertRaises(ValueError):
            resample_fixed(self.blocks,self.base,1)

    @unittest.skipIf(torch is None,"requires torch")
    def test_separate_initial_seed(self):
        seq,t,q=fixture()
        with tempfile.TemporaryDirectory() as d:
            saved=[]
            for j,start in enumerate((None,13,14)):
                path=Path(d)/str(j)
                fit(seq,t,q,"shared","gc_cpg",13,path,epochs=1,batch=4,initial_seed=start)
                saved.append(torch.load(path/"states.pt",weights_only=True))
            self.assertEqual(len({s["train_order"] for s in saved}),1)
            self.assertEqual([s["initial_seed"] for s in saved],[13,13,14])
            first,repeat,other=[s["states"][1] for s in saved]
            self.assertTrue(all(torch.equal(first[k],repeat[k]) for k in first))
            self.assertTrue(any(not torch.equal(first[k],other[k]) for k in first))
