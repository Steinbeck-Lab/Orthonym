"""the second and further prefixes of a mononuclear group are enclosed.

(the Blue Book, section "Parentheses"),: "For
mononuclear parent hydrides with two or more substituents the first cited substituent never has
enclosing marks unless it includes a locant. The second and further substituents are each enclosed
with parentheses even for simple substituents." extends it to a parent with one
substitutable position: 'cyclopropyl(phenyl)methanol (PIN)', 'bromo(nitro)(phenyl)acetic acid
(PIN)'. A first prefix that carries a locant or marks of its own is cited as it is and the
later ones are enclosed all the same: '(cyclopenta-1,4-dien-1-yl)(hydroxy)methyl' in
'3-[(S)-(cyclopenta-1,4-dien-1-yl)(hydroxy)methyl]cyclopenta-2,4-dien-1-ide (PIN)',
'(Z)-(4-chlorophenyl)(phenyl)methanone oxime'.

() gives the marks their order '{[({[( )]})]}'; the parentheses of a stereodescriptor
count, so a ring prefix with its own descriptor is '[(1S)-cyclohex-2-en-1-yl]'
and the group that holds it is cited in braces.

Every name asserted here is read back by a FRESH OPSIN call (``assert_full_rt``, full InChIKey).
"""
import pytest

from orthonym import Orthonym
from tests.support.rt_assert import assert_full_rt
from tests.support.pin_tiers import tier_row

pytestmark = pytest.mark.opsin_gate  # the names below are built with the validity gate on

# the prefix of the parent 5-methylpyrrolidin-2-one (the lactam ring is the parent, so the one-carbon group is a
# prefix of it; cyclic amides are named as pseudoketones of their ring, heading "PSEUDOKETONES", the Blue Book)
PYRROLIDINONE = "C1(C)CCC(=O)N1"


def _best_effort(smiles):
    return tier_row(smiles, "best-effort")["name"]


@pytest.mark.parametrize("smiles,expected", [
    # the first prefix has a locant: the second is enclosed
    ("OC(C1C=CCCC1)" + PYRROLIDINONE,
     "5-[(cyclohex-2-en-1-yl)(hydroxy)methyl]-5-methylpyrrolidin-2-one"),
    ("OC(c1ccc(Cl)cc1)" + PYRROLIDINONE,
     "5-[(4-chlorophenyl)(hydroxy)methyl]-5-methylpyrrolidin-2-one"),
    # a nitrile is senior to the lactam, a pseudoketone (Table 4.1 classes 14 and 16, the Blue Book)
    ("N#CC(c1ccc(Cl)cc1)" + PYRROLIDINONE,
     "(4-chlorophenyl)(2-methyl-5-oxopyrrolidin-2-yl)acetonitrile"),
    # the second and the third prefix, each enclosed
    ("OC(c1ccccc1)(c1ccc(Cl)cc1)" + PYRROLIDINONE,
     "5-[(4-chlorophenyl)(hydroxy)(phenyl)methyl]-5-methylpyrrolidin-2-one"),
    ("OC(C1CCCCC1)(C1CCCO1)" + PYRROLIDINONE,
     "5-[cyclohexyl(hydroxy)(oxolan-2-yl)methyl]-5-methylpyrrolidin-2-one"),
    # the first prefix is simple and stays bare, the later one with marks of its own stays as it is
    ("OC(c1ccccc1)" + PYRROLIDINONE,
     "5-[hydroxy(phenyl)methyl]-5-methylpyrrolidin-2-one"),
])
def test_the_prefixes_of_a_one_carbon_substituent_after_the_first_are_enclosed(smiles, expected):
    name = _best_effort(smiles)
    assert name == expected
    assert_full_rt(name, smiles)


@pytest.mark.parametrize("smiles,expected", [
    # the ring prefix opens with its own descriptor: '[(1S)-...]', and the group is cited in braces
    ("OC([C@@H]1C=CCCC1)" + PYRROLIDINONE,
     "5-{[(1S)-cyclohex-2-en-1-yl](hydroxy)methyl}-5-methylpyrrolidin-2-one"),
    ("OC([C@@H]1CCCO1)" + PYRROLIDINONE,
     "5-{hydroxy[(2S)-oxolan-2-yl]methyl}-5-methylpyrrolidin-2-one"),
    # the one-carbon group has a descriptor of its own: it stands inside the marks of the group,
    # and the group holds a '[...]', so its marks are braces, not '[' directly inside '['.
    # CHANGED ASSERTED VALUE (lane bdl, 2026-12-09; was '{(1S)-hydroxy[...]methyl}'): the descriptor is
    # bare, as 'hydroxy[...]methyl' cites no numeric locant of its own. the Blue Book "When no
    # locant is required in the name of the chiral compound, no locant is necessary before the
    # stereodescriptor"; printed '3-[(S)-(cyclopenta-1,4-dien-1-yl)(hydroxy)methyl]cyclopenta-2,4-
    # dien-1-ide (PIN)'. USER decision 2026-12-09 ("bare if no numbers"). Independent check:
    # assert_full_rt below (OPSIN full key). Mutation: reverting the descriptor block of
    # ``_add_substituent_stereo_text`` to the locanted form fails this row.
    ("O[C@H]([C@@H]1CCCO1)" + PYRROLIDINONE,
     "5-{(S)-hydroxy[(2S)-oxolan-2-yl]methyl}-5-methylpyrrolidin-2-one"),
    ("OC(c1ccc(C(F)(F)F)cc1)" + PYRROLIDINONE,
     "5-{hydroxy[4-(trifluoromethyl)phenyl]methyl}-5-methylpyrrolidin-2-one"),
])
def test_a_ring_prefix_with_a_descriptor_takes_the_next_mark_of_the_nesting_order(smiles, expected):
    name = _best_effort(smiles)
    assert name == expected
    assert_full_rt(name, smiles)


def test_the_substituent_of_an_omuralide_type_ring_cites_the_second_prefix_in_parentheses():
    # a ChEBI row of the salinosporamide family (a 5-oxopyrrolidine-2-carboxylic acid with the
    # (cyclohexenyl)(hydroxy)methyl group); the group has a stereocentre of its own and a ring
    # prefix with one
    smiles = "CCCCCC[C@H]1C(=O)N[C@](C(=O)O)([C@@H](O)[C@@H]2C=CCCC2)[C@@]1(C)O"
    # CHANGED ASSERTED VALUE (lane bdl, 2026-12-09; was '{(1S)-[(1S)-cyclohex-2-en-1-yl](hydroxy)methyl}'):
    # the one-carbon group cites no numeric locant of its own, so its descriptor is bare: the Blue Book
    # "When no locant is required in the name of the chiral compound, no locant is necessary before the
    # stereodescriptor"; printed '3-[(S)-(cyclopenta-1,4-dien-1-yl)(hydroxy)methyl]...' (PIN).
    # USER decision 2026-12-09 ("bare if no numbers"). Independent check: assert_full_rt (OPSIN full key).
    # Mutation: reverting the descriptor block of ``_add_substituent_stereo_text`` fails this test.
    name = _best_effort(smiles)
    assert "{(S)-[(1S)-cyclohex-2-en-1-yl](hydroxy)methyl}" in name, name
    assert_full_rt(name, smiles)


@pytest.mark.parametrize("smiles,expected", [
    # methanone, methanol: the second prefix is enclosed, the first with its
    # locant stays as it is
    ("O=C(c1ccccc1)c1ccc(Cl)cc1", "(4-chlorophenyl)(phenyl)methanone"),
    ("OC(c1ccccc1)c1ccc(Cl)cc1", "(4-chlorophenyl)(phenyl)methanol"),
    ("OC(c1ccccc1)C1CC=CCC1", "(cyclohex-3-en-1-yl)(phenyl)methanol"),
    ("O=C(c1ccccc1)c1cc(C)n(C)n1", "(1,5-dimethyl-1H-pyrazol-3-yl)(phenyl)methanone"),
    # 'cyclopropyl(phenyl)methanol (PIN)': both prefixes simple, unchanged
    ("OC(c1ccccc1)C1CC1", "cyclopropyl(phenyl)methanol"),
    # a multiplied prefix keeps its multiplier outside the marks (last sentence)
    ("OC(c1ccc(Cl)cc1)(c1ccc(Cl)cc1)C1CC1", "bis(4-chlorophenyl)(cyclopropyl)methanol"),
    # unchanged: two prefixes of a retained parent, 'bromo(chloro)fluoromethane'-type lists
    ("OC(=O)C(O)(c1ccccc1)c1ccc(Cl)cc1", "(4-chlorophenyl)(hydroxy)(phenyl)acetic acid"),
])
def test_the_whole_molecule_assembler_encloses_the_second_prefix_of_a_one_position_parent(
        smiles, expected):
    name = Orthonym(style="pin").name_tiered(smiles)["name"]
    assert name == expected
    assert_full_rt(name, smiles)
