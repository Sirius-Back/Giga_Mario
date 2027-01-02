import unittest
from replication_capacity import capacity,required


class Capacity(unittest.TestCase):
    def test_duplicates_and_ancestry(self):
        inventory=[(sp,"","",f,"0") for sp,f in [("human","a"),("mouse","a"),("human","a"),
                                                  ("mouse","b"),("human","c")]]
        a,b,c=list(capacity(inventory,{"a"},{"a","b"}))
        self.assertEqual([x["families"] for x in (a,b,c)],[3,2,1])
        self.assertEqual([x["paired"] for x in (a,b,c)],[1,0,0])
        with self.assertRaises(ValueError):
            list(capacity(inventory,{"c"},{"a","b"}))
        self.assertEqual(required(.01412277,.002),392)
        self.assertEqual(required(.01412277,.001),1566)
