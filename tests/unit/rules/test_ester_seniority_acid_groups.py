"""The acid with more acid groups is the parent of a polyester name, before a longer or more unsaturated acid.

The ester rule takes its criteria from through (the Blue Book), and the first of those is
: "The senior parent structure has the maximum number of substituents corresponding to the principal
characteristic group (suffix)". So a diacid esterified on both ends is the acid component before a monoacid, a ring
one too: 'bis[3-(methoxycarbonyl)phenyl] butanedioate (PIN) (not dimethyl 3,3'-[butanedioylbis(oxy)]dibenzoate; a
dicarboxylic acid is senior to two monocarboxylic acids)'. The
engine ranked chain length and unsaturation only, so once the more unsaturated acid won ties of length, a but-2-ynoate
outranked the butanedioate both ends of which it esterifies and 'methyl 4-({4-[(4-methoxy-4-oxobut-2-yn-1-yl)oxy]-4-
oxobutanoyl}oxy)but-2-ynoate' shipped as a PIN.
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.rules.ester_seniority import senior_ester

_ESTER = Chem.MolFromSmarts("[#6][CX3](=O)[OX2][#6]")


def _senior_carbonyl(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return senior_ester(mol, [m[1:] for m in mol.GetSubstructMatches(_ESTER)])[0], mol


@pytest.mark.unit
@pytest.mark.parametrize("smiles", [
    "COC(=O)C#CCOC(=O)CCC(=O)OCC#CC(=O)OC",     # butanedioate vs two but-2-ynoates (more multiple bonds)
    "COC(=O)CC(=O)OCCOC(=O)CCCC",               # propanedioate vs pentanoate (longer)
    "COC(=O)CC(=O)OCCOC(=O)C=C",                # propanedioate vs prop-2-enoate (one length, a double bond)
])
def test_the_diacid_is_the_acid_component(smiles):
    carbonyl, mol = _senior_carbonyl(smiles)
    acyl = mol.GetAtomWithIdx(carbonyl)
    chain = [nb for nb in acyl.GetNeighbors() if nb.GetAtomicNum() == 6]
    # the senior ester's acid is the diacid: its chain reaches a second carboxyl carbon through saturated carbons
    seen, frontier, carboxyls = {carbonyl}, list(chain), 1
    while frontier:
        atom = frontier.pop()
        if atom.GetIdx() in seen:
            continue
        seen.add(atom.GetIdx())
        if sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 8) == 2:
            carboxyls += 1
            continue
        frontier.extend(nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 6)
    assert carboxyls == 2, (smiles, carbonyl)


@pytest.mark.unit
def test_one_acid_group_each_keeps_the_unsaturation_order():
    carbonyl, _mol = _senior_carbonyl("COC(=O)CCOC(=O)C=C")   # carbonyl carbons: 2 (the propanoate), 7 (the acrylate)
    assert carbonyl == 7


@pytest.mark.opsin_gate
def test_the_monoacid_name_of_a_diacid_diester_is_no_pin():
    row = _tiered_namer("pin", "pin").name_tiered("COC(=O)C#CCOC(=O)CCC(=O)OCC#CC(=O)OC")
    assert row["tier"] != "pin_verified" or row["name"] == "bis(4-methoxy-4-oxobut-2-yn-1-yl) butanedioate", row
