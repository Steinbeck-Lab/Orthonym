"""A lactam of any size is the parent when it is the one neutral molecule asked about and holds the only C=O.

Cyclic amides are named as pseudoketones of their ring (heading "PSEUDOKETONES", the Blue Book), and the
senior parent "has the maximum number of substituents corresponding to the principal characteristic group"
(the Blue Book): the lactam ring, the one holder of a C=O. The lactam handler used to stop at the ring size plus eight heavy atoms,
so '1-heptylpyrrolidin-2-one' was a PIN and '1-octylpyrrolidin-2-one' was declined. Beyond that size the ring is the
parent only when the other groups are junior prefix groups (hydroxy, amino, ether, sulfide, halogen, C=C, C#C); an ion
or a salt keeps its own route, so does an ester of an inorganic acid (a nitrite, a thiocyanate), and a ring assembly
with the lactam ring in it is no lactam parent.
"""
import pytest

from tests.support.pin_tiers import assert_declined_at_default, assert_pin_at_both_tiers

PIN_ROWS = [
    ("CCCCCCCN1CCCC1=O", "1-heptylpyrrolidin-2-one"),                               # below the old limit
    ("CCCCCCCCN1CCCC1=O", "1-octylpyrrolidin-2-one"),
    ("O=C1CC(c2ccccc2)CN1Cc1ccccc1", "1-benzyl-4-phenylpyrrolidin-2-one"),
    ("OCCCCCCCCCN1CCCC1=O", "1-(9-hydroxynonyl)pyrrolidin-2-one"),
    ("NCCCCCCCCCN1CCCC1=O", "1-(9-aminononyl)pyrrolidin-2-one"),
    ("CCCCCCCC[C@H]1CCC(=O)N1", "(5S)-5-octylpyrrolidin-2-one"),
]

#: other routes name these as before: an ion and its salt, an ester of an inorganic acid
OTHER_ROUTE_PIN_ROWS = [
    ("[O-]c1ccc(CN2CCCC2=O)cc1.[Na+]", "sodium 4-[(2-oxopyrrolidin-1-yl)methyl]phenolate"),
    ("[NH3+]CCCCCCCCCCN1CCCC1=O.[Cl-]", "10-(2-oxopyrrolidin-1-yl)decan-1-aminium chloride"),
    ("O=C1CCCN1CCCCCCCCON=O", "8-(2-oxopyrrolidin-1-yl)octyl nitrite"),
    ("N#CSCCCCCCCCN1CCCC1=O", "8-(2-oxopyrrolidin-1-yl)octyl thiocyanate"),
]

#: never the lactam name as a PIN: a ring assembly that holds the lactam ring is the parent; an ester of an arsenic or
#: antimony acid outranks the lactam ('8-(2-oxopyrrolidin-1-yl)octyl dimethylarsinite'); a thiohypochlorite; an acyclic
#: part with four heteroatoms may take 'a' nomenclature
DECLINED_ROWS = [
    "O=C1CCCN1C1CCN(C1)C1CCNC1",          # not '1-([1,3'-bipyrrolidin]-3-yl)pyrrolidin-2-one'
    "O=C1CCCCN1c1ccc(nc1)-c1ccccn1",      # not '1-([2,2'-bipyridin]-5-yl)piperidin-2-one'
    "CCCCCCCCN1CCC(C1)N1CCCC1=O",
    "C[As](C)OCCCCCCCCN1CCCC1=O",         # not '1-{8-[(dimethylarsanyl)oxy]octyl}pyrrolidin-2-one'
    "CC[Sb](CC)OCCCCCCCCN1CCCC1=O",
    "ClSc1ccc(CN2CCCC2=O)cc1",
    "O=C1CCCN1CCNCCNCCNCCNC",
    "O=C1CCCN1CC(COCCOC)OCCOC",           # not '1-[2,3-bis(2-methoxyethoxy)propyl]pyrrolidin-2-one'
    "O=C1CCCN1CCOCCOCCOCCOC",
]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, pin", PIN_ROWS + OTHER_ROUTE_PIN_ROWS)
def test_pin(smiles, pin):
    assert_pin_at_both_tiers(smiles, pin)


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", DECLINED_ROWS)
def test_declined(smiles):
    assert_declined_at_default(smiles)


def test_a_second_carbonyl_closes_the_branch_whatever_the_groups(monkeypatch):
    """The carbonyl count is read from the atoms, not from the perceived groups: a C=O no group pattern covers still
    leaves the size guard as it was."""
    from rdkit import Chem

    from orthonym.assembly.handlers import lactam
    from orthonym.perception import functional_groups
    from orthonym.rules.lactams import is_monocyclic_lactam

    monkeypatch.setattr(functional_groups, "detect_functional_groups", lambda mol: {})
    for smiles, expected in (("CCCCCCCCN1CCCC1=O", True), ("CC(=O)CCCCCCCN1CCCC1=O", False)):
        mol = Chem.MolFromSmiles(smiles)
        assert lactam._the_ring_is_the_only_parent(mol, is_monocyclic_lactam(mol)) is expected, smiles
