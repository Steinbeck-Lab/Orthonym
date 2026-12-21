"""The skeletal replacement ('a') reading of two acids that no parent holds together.

(the Blue Book): "The senior parent structure has the maximum number of substituents corresponding to the
principal characteristic group (suffix)". When the path between the two acids holds a heteroatom (no carbon chain holds
both) and fewer than four heterounits (no 'a' chain holds both), every parent holds one, and "SENIORITY OF ACYCLIC
CHAINS (THE PRINCIPAL CHAIN)" decides: "The principal chain: (a) contains the greater number of heteroatoms of any
kind". An 'a' chain that holds one acid then wins over the carbon chain of the other, and a chain of four or more amide
nitrogens under an acid has an 'a' PIN (user ruling 2026-11-22). The reading used to ask for both acids
at the ends of one chain, so the substitutive names below kept the PIN label.
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling import checks_skeletal_chain as sk

pytestmark = pytest.mark.unit

# a glutamyl-alanine whose glutamyl amide nitrogen carries a tetraoxa acyl group: the chain from the alanine acid holds
# two amide nitrogens and four ether oxygens; the pentanedioic chain of the old name holds none
GLU_ALA_PEG = "OC(=O)CCC(NC(=O)CCOCCOCCOCCOC)C(=O)NC(C)C(=O)O"
GLU_ALA_PEG_OLD = "5-[(1-carboxyethyl)amino]-5-oxo-4-(2,5,8,11-tetraoxatetradecan-14-amido)pentanoic acid"
# Ala-Lys-Asn-Leu-Asn-Glu-Ala: six amide nitrogens on the chain from the C-terminal acid
HEPTAPEPTIDE = "CC(C)CC(C(=O)NC(CC(=O)N)C(=O)NC(CCC(=O)O)C(=O)NC(C)C(=O)O)NC(=O)C(CC(=O)N)NC(=O)C(CCCCN)NC(=O)C(C)N"
HEPTAPEPTIDE_OLD = ("4-[14-amino-11-(4-aminobutyl)-2,8-bis(2-amino-2-oxoethyl)-5-(2-methylpropyl)-4,7,10,13-tetraoxo-"
                    "3,6,9,12-tetraazapentadecan-1-amido]-5-[(1-carboxyethyl)amino]-5-oxopentanoic acid")


@pytest.mark.parametrize("smiles, old_name", [
    (GLU_ALA_PEG, GLU_ALA_PEG_OLD),
    (HEPTAPEPTIDE, HEPTAPEPTIDE_OLD),
])
def test_an_a_chain_that_holds_one_of_two_acids_apart_is_the_parent(smiles, old_name):
    mol = Chem.MolFromSmiles(smiles)
    assert sk._principal_apart(mol, sk._principal_carbons(mol, sk._senior_carbons(mol)))
    assert sk.a_chain_applies(mol)
    assert sk.a_chain_name_check(mol, old_name) is not None


@pytest.mark.parametrize("smiles, apart, applies", [
    ("OC(=O)CCC(NC(=O)CCOCCOCCOCCOC)C(=O)O", False, False),        # both acids on one carbon chain: it wins
    ("OC(=O)CCC(NC(=O)C)C(=O)NC(C)C(=O)O", True, False),           # apart, but no chain has four heterounits
    ("OC(=O)COCCOCCOCCOCC(=O)O", False, True),                     # one 'a' chain holds both acids
    ("OC(=O)c1ccc(cc1)C(=O)NC(C)C(=O)NCCOCCOCCOCCOC", False, False),  # a ring holds one acid: not read
])
def test_acids_held_together_or_on_a_ring_keep_the_reading(smiles, apart, applies):
    mol = Chem.MolFromSmiles(smiles)
    assert sk._principal_apart(mol, sk._principal_carbons(mol, sk._senior_carbons(mol))) is apart
    assert sk.a_chain_applies(mol) is applies


def test_a_single_acid_reading_is_unchanged():
    mol = Chem.MolFromSmiles("COCCOCCOCCOCCC(=O)NC(Cc1ccccc1)C(=O)O")
    assert sk.a_chain_applies(mol)
    assert sk.a_chain_name_check(mol, "16-benzyl-14-oxo-2,5,8,11-tetraoxa-15-azaheptadecan-17-oic acid") is None


@pytest.mark.opsin_gate
def test_the_pin_tier_ships_the_a_name(opsin_gate):
    # the 'a' writer builds the chain of the alanine acid; the glutamyl acid is '2-carboxyethyl' (as
    # '2-(2-carboxyethyl)disilane-1-carboxylic acid (PIN)'). UNVERIFIED by a printed example: the book prints
    # no 'a' acid chain with a carboxy prefix. Was: the PIN tier declined the substitutive name (no PIN).
    from orthonym.cli import _tiered_namer
    from tests.support.rt_assert import assert_full_rt
    name = "16-(2-carboxyethyl)-19-methyl-14,17-dioxo-2,5,8,11-tetraoxa-15,18-diazaicosan-20-oic acid"
    result = _tiered_namer("pin", "pin").name_tiered(GLU_ALA_PEG)
    assert (result["name"], result["tier"]) == (name, "pin_verified"), result
    assert_full_rt(name, GLU_ALA_PEG)
