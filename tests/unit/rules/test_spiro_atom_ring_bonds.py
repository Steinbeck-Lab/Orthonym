"""A spiro atom is found through ring bonds only.

DEFINITIONS (the Blue Book): "A 'spiro union' is a linkage between two rings that consists of a single
atom common to both rings." ``spiro.find_monospiro_separation_atom`` looks for the ring atom with four ring bonds whose
removal splits the ring atoms in two. It counted every bond between two ring atoms, so the bridgehead of an
adamantan-1-yl group on another ring (three cage bonds plus the bond that joins the two ring systems) passed as a spiro
atom with the other ring as its second side. The spiro namer then asked the other ring for a locant of an atom it does
not hold (a KeyError), and the error ended the naming of the whole molecule: '2-(adamantan-1-yl)pyridine' got no name
at the PIN tier and only a von Baeyer name below it. The bond that joins two ring systems is no ring bond, so it does
not count and does not make a side.

The PINs: the heterocycle is the senior ring, (the Blue Book) "The senior ring or ring system: (a) is
a heterocycle"; the acid is the principal characteristic group, so the cyclohexane carries the suffix; the cage is the
retained 'adamantan-1-yl' prefix ('adamantan-2-yl (preferred prefix)', 'also 1-isomer'). OPSIN 2.9.0 reads each
name back to the input's full InChIKey (fresh java run outside the engine). Counting every bond again (the old
``len(adj[atom])``) makes the three rows abstain at the PIN tier.
"""
import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.rules.spiro import find_monospiro_separation_atom, is_spiro_vonbaeyer
from tests.support.rt_assert import assert_full_rt

pytestmark = pytest.mark.opsin_gate

# a cage bridgehead joined by a single bond to another ring: no spiro atom
JOINED = [
    "c1ccnc(c1)C12CC3CC(CC(C3)C1)C2",
    "C1CCN(CC1)C12CC3CC(CC(C3)C1)C2",
    "OC(=O)C1CCC(CC1)C12CC3CC(CC(C3)C1)C2",
    "c1ccnc(c1)C12CCC(CC1)CC2",
]

# true spiro atoms (four ring bonds, one ring of each side), also with a ring joined by a single bond
SPIRO = [
    ("C1CCC2(C1)C1CC3CC(C1)CC2C3", 3),
    ("c1ccccc1C1CCC2(CC1)CCCC2", 9),
    ("c1ccncc1C1CCC2(CC1)CCCC2", 9),
    ("C1CC2(CCN1)C1CC3CC(C1)CC2C3", 2),
]

PINS = [
    ("c1ccnc(c1)C12CC3CC(CC(C3)C1)C2", "2-(adamantan-1-yl)pyridine"),
    ("C1CCN(CC1)C12CC3CC(CC(C3)C1)C2", "1-(adamantan-1-yl)piperidine"),
    ("OC(=O)C1CCC(CC1)C12CC3CC(CC(C3)C1)C2", "4-(adamantan-1-yl)cyclohexane-1-carboxylic acid"),
]


@pytest.mark.unit
@pytest.mark.parametrize("smiles", JOINED)
def test_a_bond_joining_two_ring_systems_makes_no_spiro_atom(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert find_monospiro_separation_atom(mol) is None
    assert is_spiro_vonbaeyer(mol) is False


@pytest.mark.unit
@pytest.mark.parametrize("smiles,spiro_atom", SPIRO)
def test_a_true_spiro_atom_is_still_found(smiles, spiro_atom):
    found = find_monospiro_separation_atom(Chem.MolFromSmiles(smiles))
    assert found is not None and found[0] == spiro_atom, found


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", PINS)
def test_the_ring_joined_to_an_adamantyl_bridgehead_gets_its_pin(smiles, expected):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"], row["is_pin"]) == (expected, "pin_verified", True), row
    assert_full_rt(expected, smiles)
