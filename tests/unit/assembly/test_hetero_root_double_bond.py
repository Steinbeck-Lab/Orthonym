"""A nitrogen-rooted prefix spells the bond order of its branch: a branch on a double bond is an ylidene.

``substituent_naming._located_fg_hetero_root`` named the branch of -N=CH2 'methyl' and built 'methylamino', the prefix of
-NH-CH3: another molecule, which the read-back then refused, and with it the whole name. Since #214 let the located
functional-group assembler name unsaturated chains, this ended the organometallic ylidene names of PubChem 23540343 and
ten more rows that 1.1.0 named; the prefix now declines, and the route that writes 'methylideneamino' names them again.
"""
import pytest
from rdkit import Chem

from orthonym.assembly.substituent_naming import _located_fg_hetero_root

pytestmark = pytest.mark.unit


def test_a_single_bonded_branch_keeps_its_prefix():
    mol = Chem.MolFromSmiles("CCNC")
    assert _located_fg_hetero_root(mol, [2, 3], 2) == "methylamino"


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,expected", [
    ("CC(=[W])/C=C\\N=C", "[(2Z)-1-methyl-3-(methylideneamino)prop-2-en-1-ylidene]tungsten"),
    ("CC(=CC(=[W])C)N=C", "[1-methyl-3-(methylideneamino)but-2-en-1-ylidene]tungsten"),
])
def test_the_ylidene_metal_names_are_back(smiles, expected):
    from orthonym import Orthonym
    row = Orthonym(general_fallback=True, general_fallback_unverified=True,
                   allow_aromatic_general=True).name_tiered(smiles)
    assert row["name"] == expected and row["tier"] == "systematic_verified", row
