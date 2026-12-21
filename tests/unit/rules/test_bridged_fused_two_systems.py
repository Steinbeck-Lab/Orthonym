"""Two fused ring systems joined by a chain atom are no bridged fused system.

``bridged_fused.detect_bridged_fused`` took every ring that shares an edge with another ring as ONE fused core, over the
whole molecule. In a molecule with two separate fused systems the chain atom that joins them then linked two atoms of
that core that are not neighbours, and it read as a methano bridge: the molecule was classed 'bridged-fused', the
bridged-fused namer declined it, and the PIN tier gave no name for '4-[(1,3-benzoxazol-2-yl)methyl]-2,3-diphenyl-3,4-
dihydroquinazoline' (a lost PIN). The test now runs per fused ring system (``bridged_fused.fused_cores``): a bridge
across one ring system closes a ring of its own, so its atoms are ring atoms. On 17,999 rows of the A/B sets and
two benchmark files the old test fired on 140 molecules, every one of them two ring systems joined through a chain
atom; the new test fires on none. The parent is the senior ring system, "general criteria for determining
ring seniority" (the Blue Book): a quinazoline before a 1,3-benzoxazole by (e) "the greater number of
skeletal atoms" (10 to 9), before a quinoline by (f) "the greater number of heteroatoms of any kind" (2 to 1). The
tubulosan skeleton, a list parent for which the book identifies no PIN (INTRODUCTION, the Blue Book), gets
its systematic name: of two nitrogenous three-ring systems the pyrido[2,1-a]isoquinoline has the greater number of
skeletal atoms (e) (14 to 13). OPSIN 2.9.0 reads each name back to the input's full InChIKey.
"""
import pytest
from rdkit import Chem

from orthonym import Orthonym
from orthonym.rules.bridged_fused import detect_bridged_fused, fused_cores
from tests.support.rt_assert import assert_full_rt

pytestmark = pytest.mark.opsin_gate

PINS = [
    ("C1=CC=C(C=C1)C2=NC3=CC=CC=C3C(N2C4=CC=CC=C4)CC5=NC6=CC=CC=C6O5",
     "4-[(1,3-benzoxazol-2-yl)methyl]-2,3-diphenyl-3,4-dihydroquinazoline"),
    ("C1=CC=C(C=C1)C2=NC3=CC=CC=C3C(N2C4=CC=CC=C4)CC5=NC6=C(C=CC=C6Cl)C=C5",
     "4-[(8-chloroquinolin-2-yl)methyl]-2,3-diphenyl-3,4-dihydroquinazoline"),
    ("CC1=Nc2ccccc2C(Cc2nc3ccccc3o2)N1C", "4-[(1,3-benzoxazol-2-yl)methyl]-2,3-dimethyl-3,4-dihydroquinazoline"),
    ("CC1=Nc2ccccc2C(Cc2nc3ccccc3s2)N1C", "4-[(1,3-benzothiazol-2-yl)methyl]-2,3-dimethyl-3,4-dihydroquinazoline"),
    ("CC[C@H]1CN2CCc3ccccc3[C@@H]2C[C@@H]1C[C@H]1NCCc2c1[nH]c1ccccc21",
     "(2S,3R,11bS)-3-ethyl-2-{[(1R)-2,3,4,9-tetrahydro-1H-pyrido[3,4-b]indol-1-yl]methyl}-1,3,4,6,7,11b-hexahydro-2H-"
     "pyrido[2,1-a]isoquinoline"),
]

# one fused system with a pyridine: never classed bridged-fused; the same name as before
CONTROLS = [
    ("CC1=Nc2ccccc2C(Cc2ccccn2)N1C", "2,3-dimethyl-4-[(pyridin-2-yl)methyl]-3,4-dihydroquinazoline"),
]


@pytest.mark.unit
@pytest.mark.parametrize("smiles,expected", PINS + CONTROLS)
def test_the_senior_fused_system_is_the_parent(smiles, expected):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"], row["is_pin"]) == (expected, "pin_verified", True), row
    assert_full_rt(expected, smiles)


@pytest.mark.unit
@pytest.mark.parametrize("smiles", [s for s, _ in PINS] + [
    "c1ccc2ccccc2c1Cc1ccc2ccccc2c1",          # two naphthalenes joined by CH2
    "c1ccc2ccccc2c1CCc1ccc2ccccc2c1",         # joined by CH2CH2
    "c1ccc2[nH]ccc2c1C(c1ccc2ccccc2c1)O",     # an indole and a naphthalene joined by CH(OH)
])
def test_two_fused_systems_are_not_bridged(smiles):
    assert detect_bridged_fused(Chem.MolFromSmiles(smiles)) is False


@pytest.mark.unit
def test_the_fused_cores():
    mol = Chem.MolFromSmiles("c1ccc2ccccc2c1Cc1ccc2ccccc2c1C1CC1")
    cores = fused_cores(mol.GetRingInfo().AtomRings())
    assert sorted(len(c) for c in cores) == [10, 10]       # the cyclopropane fuses with nothing
    assert not (cores[0] & cores[1])
