import unittest

from compara import keys,select
from windows import Components, RC


class Compara(unittest.TestCase):
    def test_strands(self):
        dna="A"*40+"C"+"G"*41
        self.assertEqual(keys(dna),keys(dna.translate(RC)[::-1]))
        self.assertIn("A"*40+"C",keys(dna))

    def test_no_reuse_across_kinds(self):
        u=Components("abc")
        u.link("a","b")
        u.link("b","c")
        x={("a","1"):dict(dna="A"*300,aa="K"*100),
           ("b","2"):dict(dna="C"*300,aa="P"*100),
           ("c","3"):dict(dna="ACG"*100,aa="T"*100)}
        for i,k in enumerate(x):
            x[k].update(species='test',locus=f'chromosome:test:{i}:10:30:1')
        a,b,c=x
        groups=select(u,{(a,b):("paralog","12",50),(b,c):("ortholog","23",60)},x,10)
        self.assertEqual(len(groups["paralog"]),1)
        self.assertEqual(len(groups["ortholog"]),0)
