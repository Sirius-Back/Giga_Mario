import itertools
import unittest

from quota_check import feasible


class ExactTests(unittest.TestCase):
    def test_exact(self):
        for sizes in ([262]+[1]*60,[81,10,9],[82,9,9],[80,12,8],[50,30,10,10],[3,3,3],[8,2]):
            if len(sizes)>10:
                self.assertFalse(feasible(sizes))
                continue
            n = sum(sizes)
            def ok(roles):
                return set(roles)=={0,1,2} and all(
                    abs(sum(s for s,r in zip(sizes,roles) if r==j)-p*n)<=max(1,n/100)
                    for j,p in enumerate((.8,.1,.1)))
            self.assertEqual(feasible(sizes),any(map(ok,itertools.product(range(3),repeat=len(sizes)))))
