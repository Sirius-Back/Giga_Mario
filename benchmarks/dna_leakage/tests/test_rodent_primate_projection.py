import io
import unittest

from rodent_primate_projection import TARGETS, audit, classify, history_index, project, summary


class HistoricalProjection(unittest.TestCase):
    def test_short_blocks_and_inversions(self):
        data=[dict(rat="chr1",macaque="chr1",start_rat=50,start_macaque=50,reverse=1)]
        chain="chain 5 chr1 500 + 49 351 chr2 600 - 40 342 2\n2 0 0\n298 0 0\n2\n"
        hits=[h for i,h in project(data,"rat",io.StringIO(chain),{},{})]
        self.assertEqual([(h[1],h[2],h[3],h[4]) for h in hits],
                         [(558,1,0,True),(260,298,1,True),(259,1,299,True)])
        self.assertEqual(classify("mouse",hits,{}),("partial",False))
        h2=[h for i,h in project(data,"macaque",io.StringIO(chain),{},{})]
        self.assertEqual([h[3] for h in h2],[299,1,0])
        self.assertEqual(classify("mouse",h2+[("chr2",259,300,0,False,"rat",3)],{}),
                         ("complete",False))

    def test_half_open_and_history(self):
        idx=history_index([("pair",0,s,"chr2",100,b"a",b"T"*300) for s in TARGETS])
        hit=("chr2",400,300,0,False,"rat",8)
        self.assertEqual(classify("mouse",[hit],idx),("complete",False))
        extra=("chr2",399,1,0,False,"macaque",9)
        self.assertEqual(classify("mouse",[hit,extra],idx),("ambiguous",True))
        self.assertEqual(classify("mm39",[],idx),("missing",False))
        with self.assertRaises(ValueError):
            history_index([])

    def test_component_contacts_and_incomplete_mappings(self):
        data=[dict(joint=i) for i in [0,0,2,3,4]]
        tracks={(i,s):[("chr2",x,300,0,False,"rat",2)]
                for s in TARGETS for i,x in enumerate((0,600,899,1199,1600))}
        del tracks[3,"human"]
        rows=audit(data,tracks,{("mouse","chr2"):([0],[1])})
        self.assertEqual([r["group"] for r in rows],[0,0,0,3,4])
        self.assertEqual([r["history_group"] for r in rows],[1,1,1,0,0])
        self.assertEqual([r["coordinate_pass"] for r in rows],[0,0,0,0,1])
        self.assertEqual(list(summary(rows))[0]["missing"],1)

    def test_distinct_parents_do_not_certify_unique_placement(self):
        hit=("chr1",10,300,0,True,"rat",6)
        self.assertEqual(classify("human",[hit,hit[:-1]+(9,)],{}),("ambiguous",False))

    def test_binary_history_reader_and_text_projection_keys(self):
        import gzip
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from intergenic_history import records

        with TemporaryDirectory() as tmp:
            archive=Path(tmp)/"prior.gz"
            with gzip.open(archive,"wt",encoding="ascii",newline="\n") as f:
                for sp in TARGETS:
                    f.write(f"pair\t0\t{sp}\tchr1\t500\t1\tACGT\n")
            idx=history_index(records(archive))
            for sp in TARGETS:
                self.assertEqual(idx[sp,"chr1"],([500],[504]))
                overlapping=("chr1",503,300,0,False,"rat",1)
                touching=("chr1",504,300,0,False,"rat",1)
                self.assertEqual(classify(sp,[overlapping],idx),("complete",True))
                self.assertEqual(classify(sp,[touching],idx),("complete",False))
