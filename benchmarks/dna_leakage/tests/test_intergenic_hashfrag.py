from pathlib import Path
import tempfile
import unittest

from intergenic_hashfrag import describe,replay,separation,split,verify_groups


class Coverage(unittest.TestCase):
    def test_external_chain_selection_is_order_independent(self):
        keys={i:i//2 for i in range(160)}
        a=split(keys)
        self.assertEqual(a,split(dict(reversed(list(keys.items())))))
        self.assertEqual(sum(r=="reserve" for r in a.values()),130)
        self.assertTrue(all(a[i]==a[i+1] for i in range(0,160,2)))

    def test_identity_thresholds_and_reverse(self):
        self.assertEqual(describe(b"A"*300,b"t"*300,True),(300,"ge80"))
        for n,b in ((209,"lt70"),(210,"70to80"),(239,"70to80"),(240,"ge80")):
            self.assertEqual(describe(b"A"*300,b"A"*n+b"C"*(300-n),False),(n,b))

    def test_all_builds_and_opposite_strand(self):
        regions={i:dict(forward=i,back=i,coarse_joint=i,human="chr1",mouse="chr2",start_h=300*i,
                        start_m=300*i,human_pos=300*i,mouse_pos=300*i) for i in (0,1)}
        seqs={(i,sp):s*300 for i,s in enumerate((b"A",b"C")) for sp in ("human","mouse")}
        roles={0:"reserve",1:"visible"}
        separation(regions,roles,seqs)
        for key in ("start_h","start_m","human_pos","mouse_pos"):
            regions[1][key]=299
            with self.assertRaises(ValueError):
                separation(regions,roles,seqs)
            regions[1][key]=300
        seqs[1,"mouse"]=b"t"*300
        with self.assertRaises(ValueError):
            separation(regions,roles,seqs)

    def test_transitive_not_direct_and_strands(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"hits.tsv"
            f.write_text("s0 s2_Reversed 25\ns1 s2 60\ns2 s2 300\ns3 s2 24\n")
            links,best,counts,strands=replay(f,4,500)
        self.assertEqual(links[25].find(0),links[25].find(1))
        self.assertNotEqual(links[60].find(0),links[60].find(1))
        self.assertFalse(0 in best)
        self.assertEqual(strands[True],1)
        names=dict(s0=0,s1=0,s2=0,s3=1,s2_Reversed=0)
        verify_groups(names,4,links[25])
        names["s2_Reversed"]=1
        with self.assertRaises(ValueError):
            verify_groups(names,4,links[25])
