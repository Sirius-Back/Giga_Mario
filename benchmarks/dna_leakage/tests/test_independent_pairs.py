import unittest

from independent_pairs import graph, orthologues, promoter, screen, old_links


class IndependentPairs(unittest.TestCase):
    def test_reverse_rows_do_not_create_new_pairs(self):
        rows = [("9606","1","Ortholog","10090","2"),("10090","2","Ortholog","9606","1"),
                ("9606","3","Ortholog","10090","4"),("9606","3","Ortholog","10090","5")]
        self.assertEqual(orthologues(rows), ({("1","2"),("3","4"),("3","5")},[("1","2")]))
        with self.assertRaises(ValueError):
            orthologues([("9606","1","Ortholog","10092","2")])

    def test_indirect_old_class_and_alias(self):
        inventory = [("human","old","ENS1","A","1"), ("mouse","m","ENS2","B","0")]
        info = {"1":("human","new","protein-coding",{"ENS3"},set()),
                "2":("mouse","m","protein-coding",{"ENS2"},set()),
                "3":("human","h","protein-coding",{"ENS4"},{"old"}),
                "4":("mouse","mm","protein-coding",set(),set()),
                "5":("human","g","protein-coding",set(),set()),
                "6":("mouse","k","protein-coding",set(),set())}
        edges = [("1","2"),("3","4"),("5","6")]
        mgi = [{"NCBI Taxon ID":"9606","EntrezGene ID":i,"DB Class Key":"42","Symbol":sym}
               for i,sym in (("9","old"),("1","new"))]
        tx = {sp:{s:[(-100,"NM_1","chr1",200,"+")] for tax,s,*_ in info.values() if tax==sp}
              for sp in ("human","mouse")}
        links = graph(inventory, [], mgi, info, edges, [])
        result, rows = screen(edges, edges, info, links, tx)
        self.assertEqual([r["pairs"] for r in result], [3,3,3,3,3,2,2,1,1])
        self.assertEqual([r["gene"] for r in rows], ["5","6"])
        self.assertEqual(old_links([{"gene":"ENS1"}],[{"gene":"ENS2","symbol":"m","species":"mouse"}],
                                   links[0],[])[1]["development"], 1)
        links = graph(inventory,[{"family":"B"}],[],info,edges,[])
        self.assertIn(links[0].find("n:1"), links[1])
        with self.assertRaises(ValueError):
            graph(inventory,[{"family":"bad"}],[],info,edges,[])

    def test_ambiguous_locus_and_negative_strand(self):
        row = ("mouse","gene",None,None,None)
        locus = [(-50,"NM_2","chr2",220,"-"),(-90,"NM_1","chr2",230,"-")]
        tx = {"mouse":{"gene":locus}}
        self.assertEqual(promoter(row,tx)["start"], 81)
        locus.append((-99,"NM_0","chr1",230,"-"))
        self.assertIsNone(promoter(row,tx))
