"""A heteromonocycle is named from its atoms in bond order, whatever order the caller passes them in.

``heterocycles.name_heterocycle`` numbers the heteroatoms along the list it is given; ``spiro._name_side_ring`` passed
the ring atoms of a set, and the 1,3-dioxepane of a spiro acylal came out '1,2-dioxepane' (a peroxide, refused by the
read-back), so ten PubChem molecules of one family lost their name."""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.rules.heterocycles import name_heterocycle
from orthonym.rules.ring_path import ring_path


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4, 5, 6], [0, 1, 6, 2, 3, 4, 5], [0, 1, 2, 3, 5, 4, 6]])
def test_the_name_does_not_depend_on_the_order_given(order):
    ring = Chem.MolFromSmiles("C1CCOCOC1")
    assert name_heterocycle(ring, order) == "1,3-dioxepane"


def test_a_path_is_kept_and_a_set_order_is_walked():
    ring = Chem.MolFromSmiles("C1CCOCOC1")
    assert ring_path(ring, [3, 4, 5, 6, 0, 1, 2]) == [3, 4, 5, 6, 0, 1, 2]
    assert ring_path(ring, [0, 1, 6, 2, 3, 4, 5]) == [0, 1, 2, 3, 4, 5, 6]


@pytest.mark.opsin_gate
def test_a_spiro_acylal_on_a_benzamide_is_named():
    name = _tiered_namer("pin", "best-effort").name_tiered(
        "O=C(NC1CCCC1)c1ccc(cc1)CNc1cccc2CCNCC3(OC(=O)CCC(=O)O3)c12")["name"]
    assert "4,7-dioxospiro[1,3-dioxepane-2,2'-" in name


def test_the_free_valence_takes_the_lowest_locant_over_both_senior_atoms():
    """1,4-diazepane joined at a carbon next to N: '-5-yl', not the symmetry-equivalent '-7-yl', whatever the
    order of the ring atoms; every N may be position 1 (``monocycle_attachment``)."""
    import itertools
    from orthonym.rules.monocycle_attachment import hetero_monocycle_attachment_locant
    mol = Chem.MolFromSmiles("N1CCNC(CC1)C")                       # ring atoms 0-6, the CH bearing CH3 is atom 4
    for order in itertools.islice(itertools.permutations(range(7)), 0, 5040, 97):
        assert hetero_monocycle_attachment_locant(mol, order, 4) == 5


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("N1CCNC(CC1)C1CCCCCCN1", "2-(1,4-diazepan-5-yl)azocane"),        # was '-7-yl' as pin_verified
    ("C1CONC1c1ccccn1", "2-(1,2-oxazolidin-3-yl)pyridine"),
    ("C1SCNC1C1CCCCCN1", "2-(1,3-thiazolidin-4-yl)azepane"),
])
def test_a_two_heteroatom_monocycle_substituent_pin(smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["name"] == name and row["tier"] == "pin_verified", row
