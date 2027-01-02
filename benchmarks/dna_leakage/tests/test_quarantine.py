import unittest

from windows import quarantine


class Quarantine(unittest.TestCase):
    def test_keep_external_drop_development(self):
        groups = {str(i):str(i//2) for i in range(220)}
        z = {str(i) for i in range(20)}
        audit = groups.copy()
        audit["20"] = audit["21"] = "0"
        audit["24"] = audit["25"] = "11"
        kept,arms,drop = quarantine(groups,audit,z,42)
        self.assertEqual(drop,{"20","21"})
        self.assertEqual(kept["22"],kept["24"])
        for roles in arms.values():
            self.assertEqual(set(roles),set(kept))
            self.assertEqual({i for i in roles if roles[i]=="zsv"},z)
