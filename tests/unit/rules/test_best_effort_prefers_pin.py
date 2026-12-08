"""A wider tier returns the PIN tier's verified PIN when one exists (user decision 2026-12-08, lane bep).

The best-effort tier named these molecules with a name of a lower class although the PIN tier names them with a PIN
read back directly: a von Baeyer substituent where the ring system takes a fusion name ("Five-membered ring
requirement", the Blue Book; 'decahydronaphthalene (PIN)'), the retained 'quinolizidine' of no PIN
status, '(phenyl)sulfonyl' for 'benzene-1-sulfonyl' when the aryl group holds a stereocentre. The von Baeyer namer of an ortho-fused ring system asks the PIN tier (``rules.fusion_name_ask``), whose
verified PIN is taken, and the sulfonyl prefix keeps its acid stem with a stereo group (``rules.oxoacid_group_prefix``); the
PIN is given at every entry point (``name_compound``, ``name_tiered``, ``name_with_confidence``)."""
import pytest

from tests.support.pin_tiers import tier_row

pytestmark = [pytest.mark.unit, pytest.mark.opsin_gate]


@pytest.mark.parametrize("smiles,name,tiers", [
    ("C1C[C@@H]2[C@@H](C1)[C@H]3C[C@H]2C[C@@H]3NC(=O)C4=CC=CC=C4C(F)(F)F",
     "N-[(3aR,4R,5S,7S,7aS)-octahydro-1H-4,7-methanoinden-5-yl]-2-(trifluoromethyl)benzamide",
     ("pin", "valid", "complete", "best-effort")),
    # the acid stem 'benzene-1-sulfonyl' with a stereo group, not '(phenyl)sulfonyl' (the Blue Book)
    ("CC[C@@H](C)C1=CC=C(C=C1)S(=O)(=O)N2CCN(CC2)CC(=O)N[C@H](C)C(C)C",
     "2-(4-{4-[(2R)-butan-2-yl]benzene-1-sulfonyl}piperazin-1-yl)-N-[(2R)-3-methylbutan-2-yl]acetamide",
     ("pin", "valid", "complete", "best-effort")),
    # valid and complete name the ring by the retained 'quinolizidine' through another producer (a lead)
    ("CCCCCCC(=O)OC[C@H]1CCCN2[C@@H]1CCCC2", "[(1S,9aR)-octahydro-2H-quinolizin-1-yl]methyl heptanoate",
     ("pin", "best-effort")),
])
def test_best_effort_returns_the_pin_tiers_pin(smiles, name, tiers):
    for tier in tiers:
        row = tier_row(smiles, tier)
        assert (row["name"], row["tier"]) == (name, "pin_verified"), (tier, row)


@pytest.mark.parametrize("smiles,name", [
    ("C1C[C@@H]2[C@@H](C1)[C@H]3C[C@H]2C[C@@H]3NC(=O)C4=CC=CC=C4C(F)(F)F",
     "N-[(3aR,4R,5S,7S,7aS)-octahydro-1H-4,7-methanoinden-5-yl]-2-(trifluoromethyl)benzamide"),
    ("CCCCCCC(=O)OC[C@H]1CCCN2[C@@H]1CCCC2", "[(1S,9aR)-octahydro-2H-quinolizin-1-yl]methyl heptanoate"),
    ("CC[C@@H](C)C1=CC=C(C=C1)S(=O)(=O)N2CCN(CC2)CC(=O)N[C@H](C)C(C)C",
     "2-(4-{4-[(2R)-butan-2-yl]benzene-1-sulfonyl}piperazin-1-yl)-N-[(2R)-3-methylbutan-2-yl]acetamide"),
])
def test_every_entry_point_gives_the_pin(smiles, name):
    """The default call (best-effort), the tiered row and the confidence dict agree."""
    from orthonym import name_compound
    assert name_compound(smiles) == name
    assert name_compound(smiles, include_confidence=True)["name"] == name
