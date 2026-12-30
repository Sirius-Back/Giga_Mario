import unittest

from rodent_primate_intervals import connect, summary


def row(x,y,f,b):
    return dict(rat="chr1",macaque="chr2",start_rat=x,start_macaque=y,forward=f,back=b,reverse=0)


class PairedIntervals(unittest.TestCase):
    def test_namespace_and_touching(self):
        data=[row(0,600,1,2),row(300,300,2,1)]
        self.assertEqual(connect(data,"joint"),[0,1])
        self.assertEqual(summary(data)[-1]["smaller"],1)

    def test_transitive_in_alternating_assemblies(self):
        data=[row(0,500,1,1),row(200,1000,2,2),row(900,2000,3,2),row(2000,1800,4,4)]
        self.assertEqual(connect(data,"interval"),[0,0,2,2])
        self.assertEqual(connect(data,"parent"),[0,1,1,3])
        self.assertEqual(connect(data,"joint"),[0,0,0,0])
        score=summary(data)[-1]
        self.assertEqual((score["groups"],score["largest"],score["smaller"]),(1,4,0))

    def test_new_chromosome(self):
        data=[row(0,0,1,2),dict(row(0,0,3,4),rat="chr2",macaque="chr1")]
        self.assertEqual(connect(data,"joint"),[0,1])
        with self.assertRaises(ValueError):
            summary([])
