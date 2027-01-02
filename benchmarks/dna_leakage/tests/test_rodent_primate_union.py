import unittest

from rodent_primate_union import TARGETS, capacity, reconcile, strata


def panel():
    # A historical contact on 0 spreads to 1 by sequence, 2 by projection, 3 by sequence.
    data=[dict(pair=i,joint=i,reverse=0) for i in range(5)]
    seq=[dict(**p,group=g,band="lt70" if i%2 else "ge80",matches=200 if i%2 else 245,
              historical_sources="pair" if g==0 else "",ambiguous_group=0,
              historical_group=int(g==0),retained=int(g!=0))
         for i,(p,g) in enumerate(zip(data,[0,0,2,2,4]))]
    coords=[dict(pair=i,group=g,uncertain_group=0,history_group=0,coordinate_pass=1,
                 **{k:"complete" for k in TARGETS},**{k+"_contact":0 for k in TARGETS})
            for i,g in enumerate([0,1,1,3,4])]
    return data,seq,coords


class CombinedHistory(unittest.TestCase):
    def test_transitive_losses(self):
        rows=reconcile(*panel())
        self.assertEqual([r["group"] for r in rows],[0,0,0,0,4])
        self.assertEqual([r["additional"] for r in rows],[0,0,1,1,0])
        scores={(r["stage"],r["band"]):r for r in strata(rows)}
        self.assertEqual(scores["eligible","all"]["pairs"],1)
        self.assertEqual(scores["initial","all"]["mixed"],1)
        self.assertEqual(scores["additional","ge80"]["shared_word"],1)
        self.assertEqual(scores["both","all"]["pairs"],3)

    def test_empty_and_overlapping_exclusions(self):
        data,seq,c=panel()
        c[3].update(mouse="partial",uncertain_group=1,coordinate_pass=0)
        c[4].update(human_contact=1,history_group=1,coordinate_pass=0)
        rows=reconcile(data,seq,c)
        self.assertEqual([r["uncertain_map"] for r in rows],[1,1,1,1,0])
        self.assertEqual(sum(r["eligible"] for r in rows),0)
        self.assertEqual(rows[1]["shared_word"],1)
        self.assertEqual(rows[4]["prior_overlap"],1)

    def test_bad_evidence(self):
        for side,i,k,v in [(0,2,"joint",1),(1,3,"pair",2),(1,1,"group",3),
                           (1,1,"matches",301),(1,2,"historical_sources","pair"),
                           (2,1,"human","missing"),(2,1,"history_group",1),(2,0,"coordinate_pass",0)]:
            args=panel()
            args[side][i][k]=v
            with self.subTest(side=side,i=i,k=k),self.assertRaises(ValueError):
                reconcile(*args)
        data,seq,c=panel()
        with self.assertRaises(ValueError):
            reconcile(data,seq[:-1],c)

    def test_visibility_bound(self):
        for n in range(240):
            slots,checks=capacity([20]*n)
            self.assertEqual(len(checks),31)
            self.assertEqual(all(r["possible"] for r in checks),n>=239)
            self.assertGreaterEqual(slots["train"],0)
        self.assertEqual(slots,dict(calibration=20,stopping=20,validation=29,test=29,train=93))

    def test_competing_roles_for_one_large_group(self):
        _,checks=capacity([550]+[1]*238)
        self.assertTrue(all(r["possible"] for r in checks if "+" not in r["roles"]))
        by_role={r["roles"]:r for r in checks}
        self.assertEqual(by_role["validation+test"]["maximum"],607)
        self.assertFalse(by_role["validation+train"]["possible"])
        self.assertEqual(by_role["calibration+stopping+validation+test+train"]["maximum"],740)

    def test_receipts_join_and_tamper(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import rodent_primate_union as pipeline
        from intergenic_repeats import write
        from zsv import save

        with TemporaryDirectory() as tmp:
            folders=[Path(tmp)/k for k in ("geometry","words","projections","combined")]
            base,seq,coords,out=folders
            for path in folders[:-1]:
                path.mkdir()
            rows,a,b=panel()
            digest=write(base/"candidates.tsv",rows)
            save(base,[dict(pairs=len(rows))],candidates=digest)
            save(seq,list(pipeline.summarize(a)),details=write(seq/"pairs.tsv",a),coordinates=digest,
                 history=pipeline.ARCHIVE,inventory={"pair":13888},references=pipeline.GENOMES)
            save(coords,list(pipeline.summary(b)),details=write(coords/"pairs.tsv",b),candidates=digest,
                 history=pipeline.ARCHIVE,chains=dict(pipeline.CHAINS.values()))
            with patch.object(pipeline,"PANEL",digest):
                pipeline.run(*folders)
                info,scores=pipeline.verified(out)
                self.assertFalse(info["necessary_conditions"])
                self.assertEqual(len(scores),20)
                self.assertEqual(len(pipeline.read(out/"bounds.tsv",info["bounds"])),31)
                with (coords/"pairs.tsv").open("a") as f:
                    f.write("changed")
                with self.assertRaises(ValueError):
                    pipeline.run(base,seq,coords,base/"other")
