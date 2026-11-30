"""Boronic acids: the parent when no senior acid is present, the prefix 'borono' otherwise, with the enclosing marks of
their nesting level.

 "Seniority order for classes" (the Blue Book): acids (class 7) are senior to amides (11) and esters (9);
 (:18318) lists "boronic acid BH(OH)2" in class 7c (:18350). (:36341): "The name borono, for -B(OH)2,
is retained and is the preselected name" (not 'dihydroxyboranyl'). (:7446): nesting order {}.
"""
import pytest

from orthonym.cli import _tiered_namer

pytestmark = pytest.mark.opsin_gate


@pytest.mark.parametrize("smiles,name", [
    # the boronic acid is the parent; the substituent takes the mark of its level ('[...(...)...]')
    ("OB(O)c1ccc(C(=O)NCC)cc1", "[4-(ethylcarbamoyl)phenyl]boronic acid"),
    ("OB(O)c1ccc(C(=O)OCC)c(F)c1", "[4-(ethoxycarbonyl)-3-fluorophenyl]boronic acid"),
    # was the false PIN 'N-benzyl-4-borono-2-fluorobenzamide'
    ("OB(O)c1ccc(C(=O)NCc2ccccc2)c(F)c1", "[4-(benzylcarbamoyl)-3-fluorophenyl]boronic acid"),
    # a senior acid keeps the prefix, now 'borono' (was 'dihydroxyboranyl')
    ("OB(O)c1ccc(C(=O)O)cc1", "4-boronobenzoic acid"),
    ("B(C1=CC=C(C=C1)OCC(=O)O)(O)O", "(4-boronophenoxy)acetic acid"),
    ("OB(O)CCC(=O)O", "3-boronopropanoic acid"),
    ("OB(O)c1ccc(C(=O)OO)cc1", "4-boronobenzene-1-carboperoxoic acid"),
])
def test_boronic_acid_pin(smiles, name):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


def test_borono_principal_check():
    from rdkit import Chem
    from orthonym.validation.spelling.checks_borono_principal import borono_principal_check as check
    amide = Chem.MolFromSmiles("OB(O)c1ccc(C(=O)NCc2ccccc2)cc1")
    assert check(amide, "N-benzyl-4-boronobenzamide") is not None
    assert check(amide, "[4-(benzylcarbamoyl)phenyl]boronic acid") is None
    assert check(Chem.MolFromSmiles("OB(O)c1ccc(C(=O)O)cc1"), "4-boronobenzoic acid") is None          # senior acid
    assert check(Chem.MolFromSmiles("OB(O)c1ccc(P(=O)(O)O)cc1"), "(4-boronophenyl)phosphonic acid") is None
    assert check(Chem.MolFromSmiles("OB(O)c1ccc(C(=O)[O-])cc1.[Na+]"), "sodium 4-boronobenzoate") is None  # an ion
    # a peroxy acid is a 7a acid, senior to boronic acid
    assert check(Chem.MolFromSmiles("OB(O)c1ccc(C(=O)OO)cc1"), "4-boronobenzene-1-carboperoxoic acid") is None
    # a nitro group is no ion; a phosphate ester (7d) is junior to boronic acid (7c)
    nitro = Chem.MolFromSmiles("OB(O)c1ccc(C(N)=O)cc1[N+](=O)[O-]")
    assert check(nitro, "4-borono-3-nitrobenzamide") is not None
    assert check(Chem.MolFromSmiles("OB(O)c1ccc(OP(=O)(O)O)cc1"), "4-boronophenyl dihydrogen phosphate") is not None
