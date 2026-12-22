"""The parent among benzene rings that tie on the number of principal characteristic groups.

The criteria in their order (``rules.benzene_parent_choice``): the lower locants for the suffix
(the Blue Book), the more prefixes, the lower prefix locant set, the
lower prefix locants in order of citation, the earlier name. Book examples: '2-(4-bromo-2-carboxy
phenoxy)-5-fluorobenzoic acid (PIN) [not 5-bromo-2-(2-carboxy-4-fluorophenoxy)benzoic acid; '2,5' is preferred to
'5,2']', '1-bromo-3-[(3-chlorophenyl)methyl]benzene (PIN)', '1-methyl-4-(phenoxymethyl)benzene (PIN)'
. Before this the phenol path broke the tie by atom rank and the benzene path by the name alone, with a
'carbon-linked' pre-filter no rule backs, so some names on the left of the rows below shipped as false PINs.
"""
import re

import pytest
from rdkit import Chem

from orthonym import Orthonym

pytestmark = [pytest.mark.opsin_gate, pytest.mark.roundtrip]

PINS = [
    # '2,4' before '4,2' (were pin_verified '4-chloro-2-[(5-ethyl-2-hydroxyphenyl)methyl]phenol' etc.)
    ("Clc1ccc(O)c(Cc2cc(CC)ccc2O)c1", "2-[(5-chloro-2-hydroxyphenyl)methyl]-4-ethylphenol"),
    ("Clc1ccc(O)c(Cc2cc(C(F)(F)F)ccc2O)c1", "2-[(5-chloro-2-hydroxyphenyl)methyl]-4-(trifluoromethyl)phenol"),
    ("Clc1ccc(O)c(Cc2cc(CO)ccc2O)c1", "2-[(5-chloro-2-hydroxyphenyl)methyl]-4-(hydroxymethyl)phenol"),
    ("Clc1ccc(O)c(Cc2cc(OC(F)(F)F)ccc2O)c1", "2-[(5-chloro-2-hydroxyphenyl)methyl]-4-(trifluoromethoxy)phenol"),
    ("Clc1ccc(O)c(CCc2cc(CC)ccc2O)c1", "2-[2-(5-chloro-2-hydroxyphenyl)ethyl]-4-ethylphenol"),
    ("NC(=O)c1ccc(Cl)cc1Cc1cc(CC)ccc1C(N)=O", "2-[(2-carbamoyl-5-chlorophenyl)methyl]-4-ethylbenzamide"),
    ("Nc1ccc(Cl)cc1Cc1cc(CC)ccc1N", "2-[(2-amino-5-chlorophenyl)methyl]-4-ethylaniline"),
    ("Clc1ccc(O)c(Cc2cc([C@@](C)(O)CCCC(C)C)ccc2O)c1",
     "2-[(5-chloro-2-hydroxyphenyl)methyl]-4-[(2S)-2-hydroxy-6-methylheptan-2-yl]phenol"),
    # the 1,2-diol ring before the 1,3-diol ring (was '2-chloro-4-[(2,3-dihydroxyphenyl)methyl]-5-methyl
    # benzene-1,3-diol')
    ("Cc1cc(O)c(Cl)c(O)c1Cc1cccc(O)c1O", "3-[(3-chloro-2,4-dihydroxy-6-methylphenyl)methyl]benzene-1,2-diol"),
    # on benzene parents; the O-, S-, Se-, Te-linked ring is compared too
    ("COc1ccc(COc2ccc(Cl)cc2)cc1", "1-chloro-4-[(4-methoxyphenyl)methoxy]benzene"),
    ("Clc1ccc(COc2ccc(CCCC)cc2)cc1", "1-butyl-4-[(4-chlorophenyl)methoxy]benzene"),
    ("Clc1ccc(CSc2ccc(CCCC)cc2)cc1", "1-butyl-4-{[(4-chlorophenyl)methyl]sulfanyl}benzene"),
    ("Clc1ccc(C[Se]c2ccc(CCCC)cc2)cc1", "1-butyl-4-{[(4-chlorophenyl)methyl]selanyl}benzene"),
    ("Clc1ccc(C[Te]c2ccc(CCCC)cc2)cc1", "1-butyl-4-{[(4-chlorophenyl)methyl]tellanyl}benzene"),
    ("c1ccc(COc2ccccc2)cc1", "(benzyloxy)benzene"),
    ("CCCCc1ccc(Cc2ccc(CCCCC)cc2)cc1", "1-butyl-4-[(4-pentylphenyl)methyl]benzene"),
    # PINs that stay
    ("Clc1ccc(Cc2ccc(CCCC)cc2)cc1", "1-butyl-4-[(4-chlorophenyl)methyl]benzene"),
    ("Clc1ccc(Cc2ccc(C(C)CC)cc2)cc1", "1-(butan-2-yl)-4-[(4-chlorophenyl)methyl]benzene"),
    ("Clc1ccc(COc2ccc(CC)cc2)cc1", "1-chloro-4-[(4-ethylphenoxy)methyl]benzene"),
    ("Clc1ccc(COc2ccc(Cl)cc2)cc1", "1-chloro-4-[(4-chlorophenoxy)methyl]benzene"),
    ("Cc1ccc(COc2ccccc2)cc1", "1-methyl-4-(phenoxymethyl)benzene"),
    ("COc1cc(O)cc(C)c1Oc1cc(C)cc(O)c1O", "3-(4-hydroxy-2-methoxy-6-methylphenoxy)-5-methylbenzene-1,2-diol"),
    ("Clc1ccc(Cc2ccc(-c3ccccc3)cc2)cc1", "4-[(4-chlorophenyl)methyl]-1,1'-biphenyl"),
    ("Brc1cccc(Cc2cccc(Cl)c2)c1", "1-bromo-3-[(3-chlorophenyl)methyl]benzene"),
    ("OC(=O)c1cc(F)ccc1Oc1ccc(Br)cc1C(=O)O", "2-(4-bromo-2-carboxyphenoxy)-5-fluorobenzoic acid"),
    # on the names (each was a false PIN with the other ring)
    ("CCCCc1ccc(COc2ccc(CCCC)cc2)cc1", "1-butyl-4-[(4-butylphenoxy)methyl]benzene"),      # 'butylpheno' < 'butylpheny'
    ("Clc1ccc(CSc2ccc(Cl)cc2)cc1", "1-chloro-4-{[(4-chlorophenyl)methyl]sulfanyl}benzene"),
    ("Oc1ccc(Cc2ccc(O)c(Cl)c2)cc1C", "2-chloro-4-[(4-hydroxy-3-methylphenyl)methyl]phenol"),
    # the old choice stands where these keys do not decide (benzene_parent_choice.legacy): an amine N that joins two
    # aromatic rings (lead L-AMINETIE), and a labelled molecule (decides first; lead L-ISOPARENT)
    ("CN(c1ccccc1)c1ccc(Cl)cc1", "4-chloro-N-methyl-N-phenylaniline"),
    ("Nc1ccc(Nc2ccc(Nc3ccccc3)cc2)cc1", "N1-(4-aminophenyl)-N4-phenylbenzene-1,4-diamine"),     # the book's PIN
    ("Cc1cc(Nc2ccc(N)c(Cl)c2)ccc1N", "N4-(4-amino-3-chlorophenyl)-2-methylbenzene-1,4-diamine"),
    ("Oc1ccc(Cl)c[13c]1Cc1cc(CC)ccc1O", "4-chloro-2-[(5-ethyl-2-hydroxyphenyl)methyl](2-13C)phenol"),
]


@pytest.mark.parametrize("smiles", [
    "CN(c1ccc(Cl)cc1)c1ccc(C)cc1",                   # a tertiary diarylamine: no PIN label from a choice not compared
    "Cc1ccc(Cc2ccc(CCCC[N+](=O)[O-])cc2)cc1",         # the nitrobutylphenyl rival has no name: below the PIN
])
def test_a_choice_that_is_not_compared_is_no_pin(smiles):
    row = Orthonym().name_tiered(smiles)
    assert row["tier"] != "pin_verified" and not row["is_pin"], row


@pytest.mark.parametrize("smiles,name", PINS)
def test_the_pin_tier_names_the_parent_by_the_criteria(smiles, name):
    row = Orthonym().name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.parametrize("smiles,name", PINS[:9])
def test_the_choice_does_not_follow_the_atom_order(smiles, name):
    """The old tie-break ended in the canonical atom rank: the reversed drawing names the same parent."""
    mol = Chem.MolFromSmiles(smiles)
    order = list(range(mol.GetNumAtoms()))[::-1]
    reversed_smiles = Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False)
    assert Orthonym().name_tiered(reversed_smiles)["name"] == name


@pytest.mark.parametrize("smiles", [
    "Clc1ccc(COc2ccc([C@H](OC)CCCC(C)C)cc2)cc1",
    "CO[C@H](CCCC(C)C)c1ccc(OCc2ccc(Cl)cc2)cc1",
])
def test_a_methyl_with_a_stray_locant_is_no_pin(smiles):
    """The substituent namer writes '(1-{...}methyl)' for an aryloxymethyl group that holds a stereodescriptor (lead):
    such a name is never labelled a PIN."""
    from orthonym.cli import _tiered_namer
    for tier in ("pin", "best-effort"):
        row = _tiered_namer("pin", tier).name_tiered(smiles)
        if re.search(r"\(1-\{.*\}methyl\)", row["name"] or ""):
            assert row["tier"] != "pin_verified" and not row["is_pin"], row
