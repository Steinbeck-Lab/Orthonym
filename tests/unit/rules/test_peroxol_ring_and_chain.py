"""A hydroperoxide on a chain that carries a ring, and on a monosubstituted ring.

"Hydroperoxides" (the Blue Book, the sentence at): "The suffix 'peroxol' is now introduced to name the group -OOH
... Method (1) leads to preferred IUPAC names", with 'pyrrolidine-1-peroxol (PIN)' and
'1,2,3,4-tetrahydronaphthalene-1-peroxol (PIN)'; the suffix decorates a skeletal atom as '-ol' does, so
the CH2 between a ring and the -OOH is the parent ('cyclohexylmethanol (PIN)', with one more oxygen:
'cyclohexylmethaneperoxol').: "The locant '1' is omitted ... in monosubstituted homogeneous
monocyclic rings", 'cyclohexanethiol (PIN)': 'cyclohexaneperoxol'.

Before: the hydroperoxide was no skeletal suffix, so the ring was the parent and the CH2 was dropped
('cyclopropane-1-peroxol' for C1CC1COO, a different molecule that the read-back refused), and the ring peroxol
kept its '1' ('cyclohexane-1-peroxol', refused by the spelling check of).

Changed asserted values: 'cyclohexane-1-peroxol' -> 'cyclohexaneperoxol' in test_heterol_suffix.py and
test_w2e_p1fg_ring_peroxol.py (quote above; OPSIN reads 'cyclohexaneperoxol' back to the structure; the rows
below fail without the change); the 'N-(2-hydroperoxyethyl)aniline' row of test_sl_g2_amine_ring_parent.py moved
to its PIN '2-anilinoethane-1-peroxol'.
"""
import pytest

import orthonym.rules.parent_selection as parent_selection
from tests.support.pin_tiers import name_and_tier

pytestmark = [pytest.mark.unit, pytest.mark.opsin_gate]


@pytest.mark.parametrize("smiles, expected", [
    # the -OOH is on the chain carbon: the chain is the parent, the ring a substituent
    ("C1CC1COO", "cyclopropylmethaneperoxol"),
    ("OOCC1CCCCC1", "cyclohexylmethaneperoxol"),
    ("OOCc1ccccc1", "phenylmethaneperoxol"),
    ("OOCc1ccccn1", "(pyridin-2-yl)methaneperoxol"),
    ("OOCC1CCOCC1", "(oxan-4-yl)methaneperoxol"),
    ("OOCCC1CC1", "2-cyclopropylethane-1-peroxol"),
    ("OOC(C)c1ccccc1", "1-phenylethane-1-peroxol"),
    ("OOC(C)(C)c1ccccc1", "2-phenylpropane-2-peroxol"),
    ("OOC(C)C1CC1", "1-cyclopropylethane-1-peroxol"),
    # a group senior to the hydroperoxide stays the principal group
    ("OOCC(=O)c1ccccc1", "2-hydroperoxy-1-phenylethan-1-one"),     # the book's example
    # the hydroperoxide ranks above the amine (class 18 before 19)
    ("OOCCNc1ccccc1", "2-anilinoethane-1-peroxol"),
])
def test_the_chain_carbon_with_the_peroxol_is_the_parent(smiles, expected):
    assert name_and_tier(smiles) == (expected, "pin_verified")


@pytest.mark.parametrize("smiles, expected", [
    ("OOC1CCCCC1", "cyclohexaneperoxol"),
    ("OOC1CC1", "cyclopropaneperoxol"),
    ("OOC1CCCC1", "cyclopentaneperoxol"),
    ("OOC1CCCCCC1", "cycloheptaneperoxol"),
    # the locant stays where the ring has another substituent or is not homogeneous
    ("CC1CCCCC1OO", "2-methylcyclohexane-1-peroxol"),
    ("OOC1CCCCC1OO", "cyclohexane-1,2-diperoxol"),
    ("OOC1CCCN1", "pyrrolidine-2-peroxol"),
    ("OOC1CCCc2ccccc12", "1,2,3,4-tetrahydronaphthalene-1-peroxol"),  # the book's example
])
def test_the_ring_peroxol_locant_follows_the_monosubstituted_ring_licence(smiles, expected):
    assert name_and_tier(smiles) == (expected, "pin_verified")


@pytest.mark.parametrize("smiles, expected", [
    ("CCOO", "ethaneperoxol"),                                          #
    ("CC(C)(CCN(C)C)OO", "4-(dimethylamino)-2-methylbutane-2-peroxol"),  #
    ("OCC1CC1", "cyclopropylmethanol"),
])
def test_the_controls_keep_their_names(smiles, expected):
    assert name_and_tier(smiles) == (expected, "pin_verified")


def test_the_tests_fail_without_the_skeletal_suffix(monkeypatch):
    """The mutation check: with the hydroperoxide off the list the ring is the parent again."""
    monkeypatch.setattr(parent_selection, "SKELETAL_SUFFIX_PGS",
                        parent_selection.SKELETAL_SUFFIX_PGS - {"hydroperoxide"})
    assert name_and_tier("C1CC1COO") != ("cyclopropylmethaneperoxol", "pin_verified")
