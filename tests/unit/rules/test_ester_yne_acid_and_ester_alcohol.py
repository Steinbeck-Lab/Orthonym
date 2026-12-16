"""Two ester shapes the PIN tier declined because its ester route built another molecule, which the read-back stopped.

An acid with a triple bond: ``rules.esters.get_acid_fragment_name`` counted only C=C bonds, so a C#C acid fell to the
saturated stem ('methyl butanoate' for methyl but-2-ynoate). Unsaturation is cited by the 'ene'/'yne' endings ("General
methodology", the Blue Book). An alcohol component that ends in an ester: the 'alkoxy...oxo' chain form of
``assembly.alkoxy_oxo_branch`` was taken on a ring only, so the PIN tier had no name for it and the ester route counted
its carbons ('pentyl benzoate'); the book prints that form in a PIN, '3-(methoxycarbonyl)phenyl 2-methoxy-2-oxoethyl
butanedioate (PIN)' (the Blue Book), and a ring acid is senior to a chain acid as the parent of the name
(``rules.ester_seniority``).
"""
import pytest

from tests.support.pin_tiers import tier_row

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("smiles, expected", [
    ("COC(=O)C#CC", "methyl but-2-ynoate"),
    ("CCOC(=O)C#C", "ethyl prop-2-ynoate"),
    ("CCOC(=O)CC#CC", "ethyl pent-3-ynoate"),
    ("COC(=O)C#CC#CC", "methyl hexa-2,4-diynoate"),
    ("COC(=O)COC(=O)c1ccccc1", "2-methoxy-2-oxoethyl benzoate"),
    ("COC(=O)CCCOC(=O)c1ccccc1", "4-methoxy-4-oxobutyl benzoate"),
    # two chain acids: the longer chain acid is the parent, as before
    ("CCOC(=O)CCOC(C)=O", "ethyl 3-(acetyloxy)propanoate"),
])
def test_the_pin_tier_names_the_ester(smiles, expected):
    for tier in ("pin", "best-effort"):
        row = tier_row(smiles, tier)
        assert (row["name"], row["tier"]) == (expected, "pin_verified"), (tier, row)


def test_the_alcohol_component_branch_needs_an_ester_oxygen():
    from rdkit import Chem
    from orthonym.assembly.alkoxy_oxo_branch import is_alkoxy_oxo_chain_branch
    ester = Chem.MolFromSmiles("COC(=O)COC(=O)c1ccccc1")     # the CH2 is on the alkoxy oxygen of the benzoate
    ether = Chem.MolFromSmiles("COC(=O)COCC")                # the CH2 is on an ether oxygen
    assert is_alkoxy_oxo_chain_branch(ester, [0, 1, 2, 3, 4], 4)
    assert not is_alkoxy_oxo_chain_branch(ether, [0, 1, 2, 3, 4], 4)


@pytest.mark.parametrize("smiles, expected", [
    # different acids on one diol: "## When anions are different, two methods are used" (the Blue Book)
    # - method (2), one principal anion and the other esters as prefixes ('(formyloxy)methyl acetate'), is
    # accepted in general nomenclature; the bare alkane with both esters as prefixes is neither method
    ("CC#CC(=O)OCCOC(=O)c1ccccc1", "2-[(but-2-ynoyl)oxy]ethyl benzoate"),
    ("CC(=O)OCCOC(=O)CC", "2-(acetyloxy)ethyl propanoate"),
])
def test_a_diol_of_two_acids_takes_method_two_at_best_effort(smiles, expected):
    row = tier_row(smiles, "best-effort")
    assert row["name"] == expected, row


@pytest.mark.parametrize("smiles, expected", [
    # an acyl group with locants is enclosed before 'oxy': '[(4-methoxy-4-oxobutanoyl)oxy]' (the Blue Book),
    # the PIN of '3-(benzoyloxy)propanoic acid (PIN)' with an unsaturated acyl group
    ("CC#CC(=O)OCCC(=O)O", "3-[(but-2-ynoyl)oxy]propanoic acid"),
    ("C=CC(=O)OCCCC(=O)OC", "methyl 4-[(prop-2-enoyl)oxy]butanoate"),
    # a glyceride anion with a locant inside it is enclosed after its own locant, as the book
    # encloses '3-[(9Z)-octadec-9-enoate]'
    ("CC(=O)OCC(OC(C)=O)COC(=O)C#CC", "propane-1,2,3-triyl 1,2-diacetate 3-(but-2-ynoate)"),
])
def test_acyl_groups_and_anions_with_locants_are_enclosed(smiles, expected):
    row = tier_row(smiles, "pin")
    assert (row["name"], row["tier"]) == (expected, "pin_verified"), row
