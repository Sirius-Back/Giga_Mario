from io import StringIO

import pytest

from livestock_projection import CHAINS, PANEL, SIDES, validate
from rodent_primate_projection import classify, project


def test_pig_orientation_of_single_base_and_full_block():
    data = [dict(pig="chr3", start_pig=500, reverse=1)]
    # Only the last pig base is covered, so it is the first base on the cattle axis.
    single = "chain 7 chr3 1500 + 799 800 chr1 2000 - 999 1000 91\n1\n"
    hit, = project(data, "pig", StringIO(single), {}, {}, sides=SIDES)
    assert hit == (0, ("chr1", 1000, 1, 0, False, "pig", 91))
    full = ("chr1", 1000, 300, 0, False, "cattle", 12)
    assert classify("human", [full, hit[1]], {("human", "chr1"): ([1000], [1001])}) == ("complete", True)
    opposite = "chain 7 chr3 1500 + 500 800 chr1 2000 + 1000 1300 91\n300\n"
    _, discordant = next(project(data, "pig", StringIO(opposite), {}, {}, sides=SIDES))
    assert classify("human", [full, discordant], {}) == ("ambiguous", False)


def test_primary_strand_is_never_reversed_by_pair_flag():
    data = [dict(cattle="chr3", start_cattle=500, reverse=1)]
    block = "chain 7 chr3 1500 + 799 800 chr1 2000 + 700 701 1\n1\n"
    hit, = project(data, "cattle", StringIO(block), {}, {}, sides=SIDES)
    assert hit[1][3:5] == (299, False)
    with pytest.raises(ValueError, match="side"):
        list(project(data, "pig", StringIO(block), {}, {}))


def test_require_entire_panel_and_all_historical_targets():
    meta = dict(candidates=PANEL, width=300, buffer=5000, counts=dict(intergenic=31850))
    row = dict(rule="joint", groups=404, pairs=31850)
    validate(meta, [row], CHAINS)
    with pytest.raises(ValueError, match="projections"):
        validate(meta, [row], {k:v for k,v in CHAINS.items() if k != ("pig","mm39")})
    with pytest.raises(ValueError, match="capacity"):
        validate(meta, [dict(row, groups=238)], CHAINS)
