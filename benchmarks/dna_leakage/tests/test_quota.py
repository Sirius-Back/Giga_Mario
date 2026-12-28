import unittest

from quota import allocate_checked


class Quotas(unittest.TestCase):
    def test_strata_smaller_than_three(self):
        g = {j:j//2 for j in range(100)}
        strata = {j:("rare" if j==0 else "pair" if j<=2 else "common") for j in range(50)}
        a,r = allocate_checked(g,42,strata=strata,support={i:i%2 for i in g})
        self.assertEqual((r["train_n"],r["val_n"],r["test_n"]),(80,10,10))
        self.assertEqual(a,allocate_checked(dict(reversed(list(g.items()))),42,strata=strata)[0])
        self.assertTrue(all(a[j]==a[j+1] for j in range(0,100,2)))

    def test_reject_giant_and_empty_classes(self):
        for g in ({i:min(i,2) for i in range(100)}, {1:1,2:2}):
            a,r=allocate_checked(g,42)
            self.assertFalse(a)
            self.assertEqual(r["status"],"infeasible")
        self.assertFalse(allocate_checked({i:i for i in range(50)},42,support=[0]*50)[0])

    def test_unbalanced_sizes(self):
        g = {i:min(i,30) for i in range(100)}
        a,r=allocate_checked(g,42)
        self.assertEqual(r["train_n"],80)
        self.assertEqual(len(a),100)
