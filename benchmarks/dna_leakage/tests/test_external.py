import unittest

from compara import select
from windows import Components


class Exclusions(unittest.TestCase):
    def test_external_component_and_kmers(self):
        def row(i,dna):
            return dict(gene=i+".1",locus=f"chromosome:z:{i}:10:30:1",species="test",
                        aa=i*100,dna=dna)
        uf=Components("abcde")
        uf.link("a","b")
        uf.link("b","c")
        uf.link("d","e")
        a,b,c,d,e=[(x,x) for x in "abcde"]
        rec={b:row("b","C"*300),c:row("c","AG"*150),d:row("d","A"*300),e:row("e","AC"*150)}
        old=[row("a","A"*300)]
        edges={(b,c):("ortholog","1",70.),(d,e):("paralog","2",30.)}
        result=select(uf,edges,rec,4,old)
        self.assertFalse(any(result.values()))
