"""An 'alkoxy...oxo' chain with a double or triple bond, as a ring branch or as an ester's alcohol component, at the PIN
tier.

The strict run names such a chain only by the located functional-group namer (the PIN branch
``alkoxy_oxo_branch.is_alkoxy_oxo_chain_branch``); the best-effort writer that names a chain starting at the free valence
runs in breadth mode only. ``chain_unsaturation.chain_multiple_bonds`` declined that chain, so the PIN tier gave no name.
For an unbranched chain of three or more carbons the multiple bonds need their locants, numbered from the free valence
("General methodology", the Blue Book), so the PIN branch now names it; the book prints the chain form of an ester
prefix in its PINs ('3-(methoxycarbonyl)phenyl 2-methoxy-2-oxoethyl butanedioate (PIN)', the Blue Book).
"""
import pytest

from tests.support.pin_tiers import tier_row


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, expected", [
    ("COC(=O)C#CCOC(=O)c1ccccc1", "4-methoxy-4-oxobut-2-yn-1-yl benzoate"),
    ("COC(=O)/C=C/COC(=O)c1ccccc1", "(2E)-4-methoxy-4-oxobut-2-en-1-yl benzoate"),
    ("COC(=O)CC#Cc1ccc(cc1F)C(=O)OC", "methyl 3-fluoro-4-(4-methoxy-4-oxobut-1-yn-1-yl)benzoate"),
    ("OC(=O)c1ccccc1C/C=C/C(=O)OC", "2-[(2E)-4-methoxy-4-oxobut-2-en-1-yl]benzoic acid"),
])
def test_the_pin_tier_names_the_unsaturated_chain(smiles, expected):
    for tier in ("pin", "best-effort"):
        row = tier_row(smiles, tier)
        assert (row["name"], row["tier"]) == (expected, "pin_verified"), (tier, row)


def test_only_the_pin_branch_and_only_three_carbons_or_more():
    from rdkit import Chem
    from orthonym.assembly.chain_unsaturation import chain_multiple_bonds
    mol = Chem.MolFromSmiles("CC#CC")                  # chain 0-1-2-3, the free valence on atom 0
    assert chain_multiple_bonds(mol, [0, 1, 2, 3], {0, 1, 2, 3}, 1) is None
    assert chain_multiple_bonds(mol, [0, 1, 2, 3], {0, 1, 2, 3}, 1, pin_chain=True) == ([], [2])
    two = Chem.MolFromSmiles("C#C")
    assert chain_multiple_bonds(two, [0, 1], {0, 1}, 1, pin_chain=True) is None


def test_a_branched_unsaturated_chain_is_not_a_pin_branch():
    from rdkit import Chem
    from orthonym.assembly.alkoxy_oxo_branch import is_alkoxy_oxo_chain_branch
    mol = Chem.MolFromSmiles("COC(=O)C=C(C)COC(=O)c1ccccc1")   # a methyl branch on the unsaturated chain
    frag = [0, 1, 2, 3, 4, 5, 6, 7]
    assert not is_alkoxy_oxo_chain_branch(mol, frag, 7)
