import unittest

from compara import distinct_loci,locus


class Chromosomes(unittest.TestCase):
    def test_overlap_and_namespace(self):
        def row(species,left,right):
            return dict(species=species,locus=f"chromosome:genome:2:{left}:{right}:-1")
        records=[row("a",10,20),row("a",21,30),row("a",20,21),row("b",10,20)]
        taken={}
        self.assertTrue(distinct_loci(records[:2],taken))
        self.assertFalse(distinct_loci(records[2:],taken))
        self.assertTrue(distinct_loci(records[3:],taken))
        self.assertNotEqual(locus(records[0])[0],locus(records[3])[0])
        self.assertFalse(distinct_loci([row("c",1,15),row("c",13,18)],taken))
        with self.assertRaises(ValueError):
            locus(row("a",30,10))
