import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from quantitative_grid import check_windows,panel


class GridGuard(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(species="human",chrom="chr1",start=i*300,strand="+",dna=c*299+"A")
                   for i,c in enumerate("ACG")]
        self.indices={"train":[0,1],"test":[2]}

    def test_exact_half_open_boundaries_and_same_role(self):
        check_windows(self.rows,self.indices)
        self.rows[1]["start"]=250
        check_windows(self.rows,self.indices)
        self.rows[2]["start"]=549
        with self.assertRaisesRegex(ValueError,"intervals"):
            check_windows(self.rows,self.indices)

    def test_rc_across_species(self):
        self.rows[2].update(species="mouse",dna="T"*300)
        with self.assertRaisesRegex(ValueError,"reverse complement"):
            check_windows(self.rows,self.indices)

    def test_absence_of_full_panel_blocks_training(self):
        with tempfile.TemporaryDirectory() as d:
            with patch("quantitative_grid.verified",return_value=({"partial":True},[])):
                with self.assertRaisesRegex(ValueError,"Incomplete"):
                    panel(Path(d))
