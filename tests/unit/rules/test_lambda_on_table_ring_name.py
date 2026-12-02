"""A ring parent from the name table cites the lambda of a ring atom with a nonstandard bonding number
(rules/lambda_table_ring.py, lambda_on_table_name).

The book's rule on nonstandard bonding numbers (the Blue Book) cites 'λn' with the atom's locant on the parent
hydride, also where the ring bonds force the number: '1,1-dimethyl-3-{[(1λ4-thian-3-yl)sulfanyl]methyl}-1λ4-thiane
(PIN)' (the Blue Book), '1H-1λ4-thiophen-1-one (PIN)' (the Blue Book). The substituted-heterocycle path took
'thiane', 'thietane', 'thiophene' or 'thiomorpholine' from the name table before the lambda branch, so
'1,1-dimethylthiane' and 'thiane-1,4-dione' were labelled PINs. A retained morpholine cites its chalcogen at locant 1
('thiomorpholine (S instead of O) (PIN)', the Blue Book), as '1λ4-thiomorpholin-1-one' already did.
"""
import pytest
from rdkit import Chem

from orthonym.rules.heterocycles import name_heterocycle
from orthonym.rules.lambda_table_ring import lambda_on_table_name

pytestmark = pytest.mark.unit


def _ring(smiles, element="S"):
    mol = Chem.MolFromSmiles(smiles)
    ring = next(r for r in mol.GetRingInfo().AtomRings() if any(mol.GetAtomWithIdx(i).GetSymbol() == element for i in r))
    return mol, ring


@pytest.mark.parametrize("smiles, table, expected", [
    ("CS1(C)CCCCC1", "thiane", "1λ4-thiane"),
    ("O=S1CCC(=O)CC1", "thiane", "1λ4-thiane"),
    ("C1CS(C1(F)F)(F)(F)(F)F", "thietane", "1λ6-thietane"),
    ("C1CS(=O)(=O)CC(=O)O1", "1,4-oxathiane", "1,4λ6-oxathiane"),
    ("O=C1CS(=O)CCN1", "thiomorpholine", "1λ4-thiomorpholine"),
    ("C1C(=O)NCC(S1(=O)=O)c1ccccc1", "thiomorpholine", "1λ6-thiomorpholine"),
])
def test_the_table_name_takes_the_lambda(smiles, table, expected):
    mol, ring = _ring(smiles)
    assert lambda_on_table_name(mol, ring, table) == expected


@pytest.mark.parametrize("smiles, table", [
    ("C1CCSCC1", "thiane"),                       # no atom with a nonstandard bonding number
    ("O=S1CC(=O)CS(=O)C1", "1,3-dithiane"),       # the lambda element occurs twice in the ring
    ("O=S1CCSCC1", "1,4-dithiane"),
])
def test_other_rings_keep_the_table_name(smiles, table):
    mol, ring = _ring(smiles)
    assert lambda_on_table_name(mol, ring, table) is None


def test_only_the_substituted_heterocycle_path_asks_for_it():
    mol, ring = _ring("CS1(C)CCCCC1")
    assert name_heterocycle(mol, ring) == "thiane"
    assert name_heterocycle(mol, ring, cite_lambda_on_table=True) == "1λ4-thiane"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("CS1(C)CCCCC1", "1,1-dimethyl-1λ4-thiane"),
    ("O=S1CCC(=O)CC1", "1λ4-thiane-1,4-dione"),
    ("C1CC(=O)CS(=O)(=O)C1", "1λ6-thiane-1,1,3-trione"),
    ("C1CS(C1(F)F)(F)(F)(F)F", "1,1,1,1,2,2-hexafluoro-1λ6-thietane"),
    ("C1=CS(C=C1)(C(F)(F)F)(C(F)(F)F)(C(F)(F)F)C(F)(F)F", "1,1,1,1-tetrakis(trifluoromethyl)-1H-1λ6-thiophene"),
    ("C1CS(=O)(=O)CC(=O)O1", "1,4λ6-oxathiane-2,4,4-trione"),
    ("O=C1CS(=O)CCN1", "1λ4-thiomorpholine-1,3-dione"),
])
def test_the_pin_tier_names_the_ring_with_lambda(smiles, name):
    from orthonym.cli import _tiered_namer
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row
