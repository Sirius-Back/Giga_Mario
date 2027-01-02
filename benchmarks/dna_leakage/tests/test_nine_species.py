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

    def test_stickleback(self):
        sp="gasterosteus_aculeatus"
        loc="primary_assembly:GAculeatus_UGA_version5:{}:356:2329:1"
        for chrom in ["VII","XXI","Y"]:
            self.assertTrue(primary(sp,loc.format(chrom)))
        for chrom in ["XXII","JACDQR010000046.1","7"]:
            self.assertFalse(primary(sp,loc.format(chrom)))
