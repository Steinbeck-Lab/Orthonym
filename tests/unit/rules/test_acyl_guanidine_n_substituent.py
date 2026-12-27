"""An acylguanidine or acylthiourea names its N-substituent once.

"Guanidine and its derivatives" (the Blue Book): "In the presence of a characteristic group having seniority
over guanidine ..., the following prefixes are used", and the book prints 'N-carbamimidoylacetamide (PIN)'
(not N-acetylguanidine): the carboxamide is the parent and the guanidine is its 'carbamimidoyl' N-substituent.
The urea analogue is printed as 'N-carbamoylbenzamide (PIN)', and H2N-CS- is 'carbamothioyl (retained name;
preferred prefix)', so an acylthiourea is named the same way.

The polyfunctional route cited such a guanidine twice, once as the amide's N-substituent and once as a
'carbamimidoylamino' prefix on carbon 1 ('N-carbamimidoyl-1-(carbamimidoylamino)acetamide'); the read-back rejected
it and the PIN tier gave no name. A group inside the branch rooted at the nitrogen of a principal carboxamide is now
left to the amide's own naming (carboxamides only: thioamide parents keep the names a later producer gives them). A
branch that only holds a principal-group atom (the side-chain acid of an aspartate in a peptide acid) still has its
groups cited, and an amine principal group keeps its polyamine names ("Polyamines", the Blue Book:
'N1-(aminomethyl)ethane-1,2-diamine (PIN)').
"""
from types import SimpleNamespace

import pytest
from rdkit import Chem

from orthonym.rules.polyfunctional_parts import _group_on_amide_nitrogen
from tests.support.pin_tiers import assert_pin_at_both_tiers, name_breadth, name_default
from tests.support.rt_assert import name_is_rt_exact

pytestmark = pytest.mark.opsin_gate

# Abstained at the PIN tier before (the guanidine or thiourea cited twice).
GAINED = [
    ("CC(=O)NC(=N)N", "N-carbamimidoylacetamide"),                              # printed PIN
    ("CCCCCCCCCCCCCCCC(=O)NC(=N)N", "N-carbamimidoylhexadecanamide"),
    ("C[C@H](N)C(=O)NC(=N)N", "(2S)-2-amino-N-carbamimidoylpropanamide"),
    ("CC(=O)NC(=S)N", "N-carbamothioylacetamide"),
    ("CCCCCCCC(=O)NC(=S)N", "N-carbamothioyloctanamide"),
    # two guanidines: the one on the amide N is its N-substituent, the other a prefix on the chain
    ("NC(=N)NC(=O)CCNC(=N)N", "N-carbamimidoyl-3-(carbamimidoylamino)propanamide"),
]

# PINs before and after: the guard leaves them as they were.
UNCHANGED = [
    ("NC(=O)NC(=N)N", "N-carbamimidoylurea"),                                   # printed PIN
    ("CN(CC(=O)O)C(=N)N", "[carbamimidoyl(methyl)amino]acetic acid"),
    ("NC(=N)NCC(=O)O", "(carbamimidoylamino)acetic acid"),
    ("O=C(Cc1ccccc1)NC(=N)N", "N-carbamimidoyl-2-phenylacetamide"),
    ("CC(=O)NC(=N)NC", "N-(N-methylcarbamimidoyl)acetamide"),
    # an aspartate's side-chain acid is a principal-group atom inside a branch that is not rooted at it
    ("CC(C)C[C@H](NC(=O)[C@H](CCCNC(=N)N)NC(=O)[C@@H](N)CC(=O)O)C(=O)O",
     "(2S)-2-{(2S)-2-[(2S)-2-amino-3-carboxypropanamido]-5-(carbamimidoylamino)pentanamido}-4-methylpentanoic acid"),
]


# Other parents: the guard keys on a carboxamide parent only (a guard on any principal group lost these PINs, and one
# on the thio, seleno and telluro amides lost the thioamide ones).
OTHER_PARENT_PINS_BOTH_TIERS = [
    ("COCCNCCNCCOC", "N1,N2-bis(2-methoxyethyl)ethane-1,2-diamine"),
    ("CCCN(C)CCOC", "N-(2-methoxyethyl)-N-methylpropan-1-amine"),
    ("CC(=S)NCCOC", "N-(2-methoxyethyl)ethanethioamide"),
    ("CC(=S)N(CCOC)CCOC", "N,N-bis(2-methoxyethyl)ethanethioamide"),
]
AMINE_PINS_DEFAULT = [
    ("NCCN(C)CCOC", "N1-(2-methoxyethyl)-N1-methylethane-1,2-diamine"),
    ("NCCN(C)CCSC", "N1-methyl-N1-[2-(methylsulfanyl)ethyl]ethane-1,2-diamine"),
]


@pytest.mark.parametrize("smiles,pin", GAINED + UNCHANGED + OTHER_PARENT_PINS_BOTH_TIERS)
def test_pin_at_both_tiers(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.parametrize("smiles,pin", AMINE_PINS_DEFAULT)
def test_amine_parent_keeps_its_pin_at_the_default_tier(smiles, pin):
    row = name_default(smiles)
    assert (row.get("name"), row.get("tier")) == (pin, "pin_verified"), row


def test_diacyl_guanidine_ships_no_wrong_name():
    # the amide's N-substituent here carries a second acyl group; whatever ships must read back to the molecule
    smiles = "CC(=O)NC(=N)NC(C)=O"
    for row in (name_default(smiles), name_breadth(smiles)):
        name = row.get("name")
        if name and row.get("tier") not in ("abstain", None):
            assert name_is_rt_exact(name, smiles), row


def _features(principal_group, principal_group_atoms, substituents):
    return SimpleNamespace(principal_group=principal_group, principal_group_atoms=principal_group_atoms,
                           substituents=substituents)


def test_root_test_drops_the_group_on_the_amide_nitrogen():
    # CC(=O)NC(=N)N: chain C0-C1, the amide N3 bonded to its carbonyl C1; the branch on C1 is the guanidine
    mol = Chem.MolFromSmiles("CC(=O)NC(=N)N")
    feats = _features("secondary_amide", [(1, 2, 3, 4)], {1: [[2], [3, 4, 5, 6]]})
    assert _group_on_amide_nitrogen(feats, "guanidine", [(3, 4, 5, 6)], mol, None, {0, 1}) == (True, [], None)


def test_root_test_keeps_a_branch_on_another_amides_nitrogen():
    # CNC(=O)C(C)NC(=O)COC: the acylamino branch on C4 holds N6 of a second amide match, but N6's carbonyl C7 is not
    # on the chain, so the branch is not the principal amide's N-substituent and its ether stays a group of its own
    mol = Chem.MolFromSmiles("CNC(=O)C(C)NC(=O)COC")
    feats = _features("secondary_amide", [(2, 3, 1, 0), (7, 8, 6, 4)],
                      {2: [[3], [1, 0]], 4: [[5], [6, 7, 8, 9, 10, 11]]})
    assert _group_on_amide_nitrogen(feats, "ether", [(9, 10, 11)], mol, None, {2, 4}) == (False, [(9, 10, 11)], None)


def test_root_test_leaves_thioamide_parents_alone():
    mol = Chem.MolFromSmiles("CC(=S)NC(=N)N")
    feats = _features("thioamide", [(1, 2, 3)], {1: [[2], [3, 4, 5, 6]]})
    kept = (False, [(3, 4, 5, 6)], None)
    assert _group_on_amide_nitrogen(feats, "guanidine", [(3, 4, 5, 6)], mol, None, {0, 1}) == kept
