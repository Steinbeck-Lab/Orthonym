"""Enclosing marks on a one-atom parent when a prefix is multiplied (USER ruling 2026-12-18).

(the Blue Book): "For mononuclear parent hydrides with two or more substituents the first cited
substituent never has enclosing marks unless it includes a locant. The second and further substituents are each
enclosed with parentheses even for simple substituents. When the simple substituent groups are accompanied by
multiplicative prefixes such as 'di' and 'tri', the multiplicative prefixes are not included in the parentheses."
PINs: 'ethyldi(methyl)phosphane', 'chlorodi(methyl)borane', 'hydroxydi(phenyl)acetic acid',
'(4-methylphenyl)di(phenyl)methyl (preferred prefix)'; a multiplied first prefix stays bare,
'trichloro(iodomethyl)silane'. The user ruled for the rule text over the book's '(R)-bromo(chloro)fluoromethane
(PIN)', so halomethanes follow it too.

The writers: ``composition_primitives.apply_mononuclear_enclosing`` (it left every prefix bare as soon as one was
multiplied), the haloalkyl group of ``rules.benzene`` and the one-position parents of
``composition_primitives.unlocanted_prefix_block`` ('chloro(difluoro)acetonitrile' put the multiplier inside). The
spelling check ``checks_marks.one_position_parent_enclosure_check`` fails a bare run. A multiplier is split off only
before a stem of a closed list, so a single group such as 'hexadecyl' or 'diazenyl' is never cut. OPSIN 2.9.0 reads
every name below to its input (pin_verified).
"""
import pytest

from orthonym import Orthonym
from orthonym.assembly.composition_primitives import apply_mononuclear_enclosing

PINS = [
    ("FC(Cl)(Cl)Br", "bromodi(chloro)(fluoro)methane"),
    ("ClC(Cl)(Cl)F", "trichloro(fluoro)methane"),
    ("BrC(Br)(Cl)Cl", "dibromodi(chloro)methane"),
    ("FC(F)(Cl)Br", "bromo(chloro)di(fluoro)methane"),
    ("FC(F)Cl", "chlorodi(fluoro)methane"),
    ("OC(F)(F)Cl", "chlorodi(fluoro)methanol"),
    ("CC(=O)NC(F)(c1ccccc1)c1ccccc1", "N-[fluorodi(phenyl)methyl]acetamide"),
    ("FC(F)(Cl)c1ccccc1", "[chlorodi(fluoro)methyl]benzene"),
    ("FC(Cl)(Cl)c1ccccc1", "[dichloro(fluoro)methyl]benzene"),
    ("FC(F)(Cl)C#N", "chlorodi(fluoro)acetonitrile"),
]
# unchanged: one kind of prefix, no multiplier, a silane from another writer, the acid
CONTROLS = [
    ("ClC(Cl)Cl", "trichloromethane"),
    ("FC(Cl)Br", "bromo(chloro)(fluoro)methane"),
    ("FC(F)(F)c1ccccc1", "(trifluoromethyl)benzene"),
    ("CC(C)(C)[Si](C)(C)c1ccccc1", "tert-butyldi(methyl)(phenyl)silane"),
    ("FC(F)(Cl)C(=O)O", "chlorodi(fluoro)acetic acid"),
    ("OC(c1ccccc1)(c1ccccc1)C(=O)O", "hydroxydi(phenyl)acetic acid"),
]


@pytest.mark.opsin_gate
@pytest.mark.unit
@pytest.mark.parametrize("smiles,name", PINS + CONTROLS)
def test_a_multiplier_stays_outside_the_marks(smiles, name):
    row = Orthonym(style="pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (name, "pin_verified"), row


@pytest.mark.unit
def test_only_a_known_stem_is_split_from_its_multiplier():
    assert apply_mononuclear_enclosing(["bromo", "dichloro", "fluoro"], True) == ["bromo", "di(chloro)", "(fluoro)"]
    assert apply_mononuclear_enclosing(["trichloro", "fluoro"], True) == ["trichloro", "(fluoro)"]
    # single groups that start with a multiplier's letters are never cut: the old all-bare form stays
    for group in ("hexadecyl", "tetradecyl", "diazenyl", "disulfanyl"):
        assert apply_mononuclear_enclosing(["chloro", group], True) == ["chloro", group]
