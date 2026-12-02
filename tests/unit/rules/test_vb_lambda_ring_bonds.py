"""The λ of a ring 'a'-prefix atom is judged by its RING bonds (rules/ring_replacement.py `vb_lambda_for_atom`).

The nonstandard bonding number of a ring atom is cited with λ (the Blue Book), in a von Baeyer name before the
'a' prefix (the Blue Book: '3λ4-thiabicyclo[3.2.1]octane (PIN)'). The 'a'-prefix path leaves out a
λ that the ring bonds alone force, by the OPSIN reading convention (each skeletal atom takes the lowest valid valence
at least its number of skeletal bonds; an all-tellurium cage's bridgehead Te); the book cites even such a λ
('4λ4-thiaspiro[3.5]nonane (PIN)', the Blue Book), so that case stays a known gap. An exocyclic =O, =S or a
substituent is no ring bond: the cage P of a phosphate ester has three ring bonds and valence 5, so it is 1λ5.
"""
import pytest
from rdkit import Chem

from orthonym.rules.ring_replacement import vb_lambda_for_atom

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("smiles, element, expected", [
    ("S=P12OCC(CO1)CO2", "P", 5),                 # three ring bonds, =S: λ5
    ("OC(=O)C12COP(=O)(OC1)OC2", "P", 5),
    ("CS1(C)CC2CCC1C2", "S", 4),                  # two ring bonds, two methyl groups: λ4
    ("C1CC2CCC1S2", "S", None),                   # a plain ring S(II)
])
def test_the_lambda_counts_ring_bonds_only(smiles, element, expected):
    mol = Chem.MolFromSmiles(smiles)
    idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == element and a.IsInRing())
    assert vb_lambda_for_atom(mol, idx) == expected


@pytest.mark.opsin_gate
def test_a_cage_phosphate_acid_is_named_with_lambda_at_the_pin_tier():
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered("OC(=O)C12COP(=O)(OC1)OC2")
    assert (row["name"], row["tier"]) == ("1-oxo-2,6,7-trioxa-1λ5-phosphabicyclo[2.2.2]octane-4-carboxylic acid",
                                          "pin_verified"), row


def test_the_bicyclo_numbering_reads_the_total_degree():
    """The bicyclo numbering tie-break keeps the total degree: this change moves no locant (the order of λ against
    the suffix is an open ruling)."""
    mol = Chem.MolFromSmiles("C12S(=O)CC(C1)SC2C(=O)O")
    s_oxide = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "S" and a.GetDegree() == 3)
    assert vb_lambda_for_atom(mol, s_oxide) == 4
    assert vb_lambda_for_atom(mol, s_oxide, ring_bonds_only=False) is None


@pytest.mark.opsin_gate
def test_a_lambda_atom_beside_a_plain_one_keeps_the_suffix_numbering():
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "best-effort").name_tiered("C12S(=O)CC(C1)SC2C(=O)O")
    assert row["name"] == "5-oxo-2,5λ4-dithiabicyclo[2.2.1]heptane-3-carboxylic acid", row


@pytest.mark.parametrize("prefix, multiplier", [
    ("2,2,2,2-tetraiodo-2λ5-phosphaethyl", "bis"),         # a substituted prefix: 'bis', λ or not
    ("1,1-diphenyl-2-oxa-1λ5-phosphaeth-1-en-1-yl", "bis"),
    ("1λ5-phosphanyl", "di"),
])
def test_a_lambda_in_a_prefix_does_not_change_its_multiplier(prefix, multiplier):
    from orthonym.assembly.naming_utils import get_multiplier_prefix
    assert get_multiplier_prefix(2, prefix) == multiplier
