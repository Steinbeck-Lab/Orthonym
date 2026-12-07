"""A ketone suffix whose locant carries added indicated hydrogen is locanted, so ``parent_to_prefix`` declines it.

"'Added indicated hydrogen' is cited in parentheses after the locant of the structural feature to which it refers"
(heading "'Added indicated hydrogen'", the Blue Book, example 'naphthalen-1(2H)-one (PIN)'): 'thiophen-2(5H)-one'
carries the locant 2. The locanted-ketone guards read only bare numbers before '-one' / '-dione', so such a name fell to
the unlocanted branch, which spliced 'oxo' onto the locanted stem: '5-hexyl-4-hydroxy-5-methylthiophen-2(5H)-one' became
'oxo-5-hexyl-4-hydroxy-5-methylthiophen-2(5H)-yl', which is no prefix of the fragment. The default tier's first run kept
the acid it named with that prefix in the fragment cache, its re-run built the acylamino arm from the cached name, and the
molecule was declined.
"""
import pytest

from orthonym.assembly.substituent_naming import ATTACH_LOCANT_UNKNOWN, parent_to_prefix
from orthonym.cli import _tiered_namer


@pytest.mark.unit
@pytest.mark.parametrize("parent", [
    "5-hexyl-4-hydroxy-5-methylthiophen-2(5H)-one",
    "4-hydroxyfuran-2(5H)-one",
    "2-hydroxy-1,3-thiazol-4(5H)-one",
    "6-hydroxypyrimidine-2,4(1H,3H)-dione",
    "4a-methyl-4,4a,5,6,7,8-hexahydronaphthalen-2(3H)-one",
])
def test_added_hydrogen_ketone_is_declined(parent):
    assert parent_to_prefix(parent, 4, attach_locant=ATTACH_LOCANT_UNKNOWN) is None


@pytest.mark.unit
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CCCCCCC1(C)SC(=O)C=C1OCC(=O)NCC(=O)O",
     "{2-[(2-hexyl-2-methyl-5-oxo-2,5-dihydrothiophen-3-yl)oxy]acetamido}acetic acid"),
    ("O=C1SCC(OCC(=O)NCC(=O)O)=C1", "{2-[(5-oxo-2,5-dihydrothiophen-3-yl)oxy]acetamido}acetic acid"),
    ("O=C1OCC(OCC(=O)NCC(=O)O)=C1", "{2-[(5-oxo-2,5-dihydrofuran-3-yl)oxy]acetamido}acetic acid"),
])
def test_ring_oxy_acetamido_arm_keeps_the_pin(smiles, name):
    r = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (r["name"], r["tier"]) == (name, "pin_verified")
