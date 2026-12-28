import unittest

from nine_species import primary,quota


class Extension(unittest.TestCase):
    def test_capacity(self):
        self.assertEqual([quota(n) for n in (124,125,249,250,1249,2500)],[0,25,45,50,245,250])

    def test_assembly(self):
        loc="primary_assembly:ASM223467v1:17:12497233:12497301:-1"
        self.assertTrue(primary("oryzias_latipes",loc))
        self.assertFalse(primary("oryzias_latipes",loc.replace(":17:",":scaffold:")))
        self.assertFalse(primary("gallus_gallus",loc))
