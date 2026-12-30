import unittest

from intergenic_roles import allowed, assign, exposure


class FrozenRoles(unittest.TestCase):
    def test_hash_order_and_chains(self):
        chains={i:i//2 for i in range(514)}
        result=assign(chains)
        self.assertEqual(result,assign(dict(reversed(list(chains.items())))))
        self.assertEqual(sum(r=="cal" for r in result.values()),52)
        self.assertTrue(all(result[2*i]==result[2*i+1] for i in range(257)))
        with self.assertRaises(ValueError):
            assign({1:1})

    def test_guard_controls_across_thresholds(self):
        roles=dict(enumerate(("cal","source_val","val","test","pool","pool","pool")))
        g={25:dict(enumerate(((0,0),(1,1),(2,2),(3,4),(1,5),(5,5),(6,6)))),
           60:dict(enumerate(((0,0),(1,1),(2,7),(3,4),(4,5),(0,5),(6,6))))}
        pools,conflicts=allowed(roles,g,0)
        self.assertFalse(any(conflicts.values()))
        self.assertEqual(pools,dict(naive={2,3,6},hf25={3,6},hf60={2,3,6},chain={6}))
        g[25][3]=(3,0)
        self.assertEqual(allowed(roles,g,0)[1]["cal_test_25"],1)

    def test_distinguish_aligned_partner_and_chain(self):
        chains={0:1,1:1,2:2,3:3}
        g={25:{0:(1,1),1:(2,1),2:(3,4),3:(4,4)}}
        c=exposure(chains,g,0,[0,2],{1,2,3})
        self.assertEqual((c["n"],c["paired"],c["chain"],c["hf25"]),(3,1,2,1))
