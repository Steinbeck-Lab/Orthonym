"""Of two esters whose acid chains have one length, the more unsaturated acid is the parent of the name.

The ester a functional class name is built on is the one of the senior acid: '4-[(3-ethoxy-3-oxopropanoyl)oxy]phenyl
methyl butanedioate (PIN) (not ethyl 4-[(4-methoxy-4-oxobutanoyl)oxy]phenyl propanedioate; butanedioate is preferred to
propandioate)' (the Blue Book). Between chains of one length, "SENIORITY CRITERIA APPLICABLE TO RINGS, RING
SYSTEMS, OR ACYCLIC CHAINS": the senior principal chain "(a) has the greater number of multiple bonds;
(b) has the greater number of double bonds", and only then the number of substituents. The engine compared
length, then substituents, so 'methyl 3-[(prop-2-enoyl)oxy]propanoate' (the substituted propanoate) was taken for the
acrylate ester; it shipped as a PIN once the acyloxy prefix was enclosed.
An acid that carries an acyloxy group holds a second C=O, and its name was looked up by capping the wrong one, so
'3-[(2-methylprop-2-enoyl)oxy]propanoic' got no name.
"""
import pytest
from rdkit import Chem

from orthonym.cli import _tiered_namer
from orthonym.rules.ester_seniority import senior_ester


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("COC(=O)CCOC(=O)C=C", "3-methoxy-3-oxopropyl prop-2-enoate"),
    ("COC(=O)CCCOC(=O)C=CC", "4-methoxy-4-oxobutyl but-2-enoate"),
    ("COC(=O)C#CCOC(=O)C=CC", "4-methoxy-4-oxobut-2-yn-1-yl but-2-enoate"),      # more double bonds
    ("COC(=O)CCCCCOC(=O)C=CC=CC", "6-methoxy-6-oxohexyl hexa-2,4-dienoate"),
    ("COC(=O)C=CCCCOC(=O)C=CC=CC", "6-methoxy-6-oxohex-4-en-1-yl hexa-2,4-dienoate"),  # more multiple bonds
    ("COC(=O)CCCCOC(=O)C#CCC", "5-methoxy-5-oxopentyl pent-2-ynoate"),
    # chains of one length and one unsaturation: the substituted acid is senior ('phenyl 3-(benzoyloxy)benzoate')
    ("CCOC(=O)CCOC(=O)CC", "ethyl 3-(propanoyloxy)propanoate"),
])
def test_the_more_unsaturated_acid_is_the_parent(smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert row["name"] == name and row["tier"] == "pin_verified", row


@pytest.mark.unit
def test_the_seniority_key_counts_unsaturation_before_substituents():
    mol = Chem.MolFromSmiles("COC(=O)CCOC(=O)C=C")      # carbonyl carbons: 2 (the propanoate), 7 (the acrylate)
    esters = [m[1:] for m in mol.GetSubstructMatches(Chem.MolFromSmarts("[#6][CX3](=O)[OX2][#6]"))]
    assert sorted(e[0] for e in esters) == [2, 7] and senior_ester(mol, esters)[0] == 7


@pytest.mark.unit
def test_an_acid_with_an_acyloxy_group_is_named_from_its_own_carbonyl():
    from orthonym.rules.esters import get_acid_fragment_name
    mol = Chem.MolFromSmiles("CC(=C)C(=O)OCCC(=O)OCC")
    acid = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]                   # through the =O of the propanoyl group; atom 10 is the ester O
    assert mol.GetAtomWithIdx(9).GetSymbol() == "O" and mol.GetAtomWithIdx(10).GetSymbol() == "O"
    assert get_acid_fragment_name(mol, acid) == "3-[(2-methylprop-2-enoyl)oxy]propanoic"
