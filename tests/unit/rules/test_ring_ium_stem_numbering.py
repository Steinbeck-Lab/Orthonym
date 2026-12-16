"""The '-ium' name of a protonated ring nitrogen cites its prefixes in the numbering its hydro stem uses.

``ring_ium_prefixes.ring_ium_with_prefixes`` numbered the prefixes on the substituted ring and the stem on the bare
ring; where the two ran in opposite directions the group landed on the wrong atom: OCCC1=[NH+]CCC1 came out
'2-(2-hydroxyethyl)-3,4-dihydro-2H-pyrrol-1-ium' (a different compound, refused by the read-back), and that wrong
intermediate took the place of the right name of the routes after it, so ylides such as
'[5-(2-amino-2-methylbutyl)-2,2-dimethyl-3,4-dihydro-2H-pyrrol-1-ium-1-yl]azanide' (PubChem 91352412) lost their name."""
import pytest

from orthonym.cli import _tiered_namer
from orthonym.rules.charged_router import _reenter


@pytest.mark.opsin_gate
def test_a_disagreeing_stem_is_declined():
    assert _reenter("OCCC1=[NH+]CCC1", "pin") != "2-(2-hydroxyethyl)-3,4-dihydro-2H-pyrrol-1-ium"
    assert _reenter("CC1=[NH+]CCC1", "pin") == "5-methyl-3,4-dihydro-2H-pyrrol-1-ium"
    assert _reenter("OC(=O)C1CC[NH+](C)CC1", "pin") == "4-carboxy-1-methylpiperidin-1-ium"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("OCCC1=[N+](CCC1)[NH-]", "[5-(2-hydroxyethyl)-3,4-dihydro-2H-pyrrol-1-ium-1-yl]azanide"),
    ("CCC(C)(CC1=[N+](C(CC1)(C)C)[NH-])N",
     "[5-(2-amino-2-methylbutyl)-2,2-dimethyl-3,4-dihydro-2H-pyrrol-1-ium-1-yl]azanide"),
])
def test_a_ring_ylide_with_a_suffix_group_is_named(smiles, name):
    assert _tiered_namer("pin", "best-effort").name_tiered(smiles)["name"] == name


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    # the numberings differ only by a symmetry of the ring: the read-back keeps the name
    ("OC(=O)C1=CC[NH2+]CC1", "4-carboxy-1,2,3,6-tetrahydropyridin-1-ium"),
    # a ring S or O is no hydro position
    ("OC(=O)C1CSC(C)=[NH+]1", "4-carboxy-2-methyl-4,5-dihydro-1,3-thiazol-3-ium"),
    ("OCC1COC(C)=[NH+]1", "4-(hydroxymethyl)-2-methyl-4,5-dihydro-1,3-oxazol-3-ium"),
])
def test_a_right_ring_ium_pin_is_kept(smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["name"] == name and row["tier"] == "pin_verified", row
