import itertools
import unittest

from fold_capacity import available, count, pack, HALF, SCORE, QUERY, SHIFT


class Capacity(unittest.TestCase):
    def test_chain_and_touching(self):
        for size in range(7):
            for xs in itertools.combinations(range(8),size):
                expected = max(n for n in range(size+1) for group in itertools.combinations(xs,n)
                               if all(b-a>=3 for a,b in zip(group,group[1:])))
                self.assertEqual(len(pack(xs+xs,3)),expected)
        self.assertEqual(pack([0,2,4],4),[0,4])

    def test_full_containment_and_old_masks(self):
        center = 3*HALF
        d = SCORE-QUERY
        self.assertEqual(count([center],[center-d,center+d,center+d+1]),(1,1,2,1,1))
        track = dict(test=[center],train=[center+2*HALF+SHIFT],kept_val=[])
        a = dict(available(track,5*HALF,[center-HALF-QUERY]))
        self.assertEqual(a,dict(fold=[center],old_short=[center],old_extended=[]))
        track["train"][0]-=1
        self.assertEqual(dict(available(track,5*HALF,[]))["fold"],[])
