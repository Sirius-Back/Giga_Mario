import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"torch missing")
class CorpusTests(unittest.TestCase):
    def test_exclusion(self):
        from pretrain_control import words,corpus
        x=np.random.default_rng(42).integers(4,size=(30,64))
        self.assertEqual(words(x[0]),words(x[0].astype(np.uint8)))
        self.assertIn(bytes(x[0,-16:].tolist()),words(x[0]))
        self.assertTrue(all(len(s)==16 for s in words(x[0])))
        a=corpus((x,x),101,128)
        self.assertEqual(words(x[0]),words(3-x[0,::-1]))
        self.assertFalse(set.union(*map(words,x))&set.union(*map(words,a)))
        np.testing.assert_array_equal(a,corpus((x,x),101,128))
