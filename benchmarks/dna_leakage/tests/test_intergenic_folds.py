import unittest

from intergenic_folds import HALF, QUERY, SCORE, SHIFT, options, bound


class NativePairs(unittest.TestCase):
    def test_scoring_interval_and_guard_edges(self):
        x=4*HALF
        d=SCORE-QUERY
        track={"test":[x-d-1,x-d,x+d,x+d+1],"train":[x-d-2*HALF-SHIFT],"kept_val":[x+d+2*HALF]}
        rows=list(options(x,track,10*HALF,{100:[x+d+HALF+100]}))
        self.assertEqual(rows,[[x-d,x+d]]*5+[[]])
        track["train"][0]+=1
        track["kept_val"][0]-=1
        self.assertEqual(list(options(x,track,10*HALF,{}))[2:4],[[x+d],[]])

    def test_physical_bounds_and_historical_envelope(self):
        x=HALF
        track={"test":[x-1,x,x+1],"train":[],"kept_val":[]}
        r=list(options(x,track,3*HALF,{1185:[2*x+1185]}))
        self.assertEqual(r[1],[x,x+1])
        self.assertEqual(r[4],[x])
        self.assertFalse(r[5])

    def test_unpaired_targets_do_not_relax_joint_bound(self):
        h={0:("a",[20]),1:("a",[40]),2:("a",[50]),3:("b",[20])}
        m={0:("a",[20]),1:("b",[20]),2:("c",[20]),4:("d",[20])}
        r=bound({"human":h,"mouse":m},"history")
        self.assertEqual((r["human"],r["mouse"],r["paired"],r["upper"]),(4,4,3,1))
        self.assertEqual((r["human_anchors"],r["mouse_pack"]),(3,3))
        self.assertEqual(bound({"human":{},"mouse":m},"train")["upper"],0)

    def test_archive_keys_join_reference_chromosomes(self):
        import gzip
        import hashlib
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from intergenic_folds import historical
        data=(b"v04/windows\t0\tmm39\tchr2\t10\t.\tAAAA\n"
              b"v05/map\t0\thuman\tchr3\t100\t.\tACGT\n"
              b"v08/candidates\t1\tmouse\tchr1\t22\t.\tACGTAA\n")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"input.gz"
            p.write_bytes(gzip.compress(data))
            with patch("intergenic_folds.ARCHIVE",hashlib.sha256(data).hexdigest()):
                old=historical(p)
            self.assertEqual(set(old),{("human","chr3"),("mouse","chr1")})
            self.assertEqual(old["human","chr3"][2],[102])
            self.assertEqual(old["mouse","chr1"][3],[25])
