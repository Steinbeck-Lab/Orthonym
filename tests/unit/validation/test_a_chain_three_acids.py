"""The skeletal replacement ('a') reading of three or more principal groups.

(the Blue Book) gives the parent the most principal groups. An 'a' chain holds two acids at its ends; when no
ring parent holds one (no acid on a ring atom) and no framework of acyclic carbons touches three (no carbon chain holds
three: an unbranched chain with three carboxy groups names them all by 'carboxylic acid'), it holds
as many as any carbon parent and wins on heteroatoms. By the 2026-11-22 ruling a chain of four or
more amide nitrogens under an acid has an 'a' PIN, so the substitutive names of such poly-gamma-glutamates and
glutathione oligomers are not the PIN. The reading used to stop at two principal groups.
"""
import pytest
from rdkit import Chem

from orthonym.validation.spelling import checks_skeletal_chain as sk

pytestmark = pytest.mark.unit

# gamma-Glu-Cys-gamma-Glu-Cys-Gly: three acids, a chain of amide nitrogens holds two at its ends
GSH_DIMER = "N[C@@H](CCC(=O)N[C@@H](CS)C(=O)N[C@@H](CCC(=O)N[C@@H](CS)C(=O)NCC(=O)O)C(=O)O)C(=O)O"
# poly-gamma-glutamate of six residues: seven acids
POLY_GAMMA_GLU = ("N[C@H](CCC(=O)N[C@H](CCC(=O)N[C@H](CCC(=O)N[C@H](CCC(=O)N[C@H](CCC(=O)O)C(=O)O)C(=O)O)C(=O)O)"
                  "C(=O)O)C(=O)O")
# Asp acylated by Ac-Glu-Gly-Gly-Gly: the 'a' chain from the Asp acid to the Glu acid holds four amide nitrogens
ASP_GLU = "OC(=O)CC(C(=O)O)NC(=O)CNC(=O)CNC(=O)CNC(=O)C(CCC(=O)O)NC(C)=O"


@pytest.mark.parametrize("smiles", [GSH_DIMER, POLY_GAMMA_GLU, ASP_GLU])
def test_an_a_chain_that_holds_two_of_three_acids_is_read(smiles):
    assert sk.a_chain_applies(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles", [
    # an acid on a ring atom: a ring parent may hold it, not read
    "OC(=O)CC(c1ccc(cc1)C(=O)O)NC(=O)CNC(=O)CNC(=O)CNC(=O)C(CCC(=O)O)NC(C)=O",
    # one carbon framework touches three acids: a carbon parent may hold three, not read
    "OC(=O)CC(CC(=O)O)(CC(=O)O)NC(=O)CNC(=O)CNC(=O)CNC(=O)C(CCC(=O)O)NC(C)=O",
    # three acids, no chain of four heterounits between two of them
    "OC(=O)CC(C(=O)O)NC(=O)C(CCC(=O)O)NC(C)=O",
])
def test_three_acids_outside_the_reading(smiles):
    assert not sk.a_chain_applies(Chem.MolFromSmiles(smiles))


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [GSH_DIMER, POLY_GAMMA_GLU, ASP_GLU])
def test_the_pin_tier_declines_the_substitutive_name(smiles, opsin_gate):
    # the writer builds no 'a' name for three acids: a missing PIN, not the substitutive name as a false one
    from orthonym.cli import _tiered_namer
    assert _tiered_namer("pin", "pin").name_tiered(smiles)["tier"] == "abstain"
