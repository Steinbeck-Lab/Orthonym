"""The class word 'acid' of a carboxylic acid name is no unit of its own for the reader coverage.

A kept PIN re-run name is certified as the PIN only when a reader models every unit of it
(``assembly.pin_rerun.rerun_name_certified``, ``validation.spelling.coverage``). The word 'acid' of
'pentanoic acid' names no position, so after a modelled unit with a carboxylic acid ending ('-oic',
'-carboxylic', and) it is folded into that unit; before, no '... acid' name was ever
fully covered. The chalcogen, peroxy, imidic and hydroxamic acids ('N-hydroxyacetamide (PIN) (not
acetohydroxamic acid)', the Blue Book), the sulfonic and sulfinic acids, an 'S-acid' or 'O-acid' and an
adduct word stay unmodelled.
"""
import pytest

from orthonym.cli import _tiered_namer
from orthonym.validation.spelling.coverage import name_coverage


@pytest.mark.unit
@pytest.mark.parametrize("name", [
    "pentanoic acid",
    "4-amino-5-oxopentanoic acid",
    "(2E)-but-2-enoic acid",
    "hexanedioic acid",
    "benzoic acid",
    "benzene-1,2-dicarboxylic acid",
    "cyclohexanecarboxylic acid",
    "2-(1-carboxyethyl)pentanoic acid",
    "acetic acid",                                  # the retained 'acetic' read as the ethane chain
    "phenylacetic acid",
])
def test_a_carboxylic_acid_name_is_fully_covered(name):
    cov = name_coverage(name)
    assert cov.full and "acid" not in cov.unmodelled, cov


@pytest.mark.unit
@pytest.mark.parametrize("name", [
    "butanethioic S-acid",
    "but-2-enethioic acid",
    "cyclohexanecarbothioic acid",
    "butaneperoxoic acid",
    "pent-2-enohydroxamic acid",
    "but-2-enimidic acid",
    "benzenesulfonic acid",
    "4-carboxybenzene-1-sulfonic acid",
    "phenylboronic acid",
    "thioacetic acid",
    "peroxyacetic acid",
    "propanoic acid—hydrogen chloride (1/1)",
])
def test_other_acids_stay_uncovered(name):
    assert not name_coverage(name).full


# two kept re-run names that only the word 'acid' kept from the PIN label
RERUN_PINS = [
    ("CCCCC/C=C\\C/C=C\\[C@H](O)[C@@H]1O[C@@H]1CCCCCCC(=O)O",
     "7-{(2R,3S)-3-[(1S,2Z,5Z)-1-hydroxyundeca-2,5-dien-1-yl]oxiran-2-yl}heptanoic acid"),
    ("CC[C@H](O)/C=C/[C@@H]1C(=O)C=C[C@@H]1CCCCCCCC(=O)O",
     "8-{(1S,5S)-5-[(1E,3S)-3-hydroxypent-1-en-1-yl]-4-oxocyclopent-2-en-1-yl}octanoic acid"),
    # the '-carboxylic' ending: '3-(2-iminopropyl)cyclohexane-1-carboxylic acid (PIN)', the Blue Book
    ("OC(=O)C1CCC(CC1)[C@H](O)/C=C\\C/C=C\\CCCCC",
     "4-[(1S,2Z,5Z)-1-hydroxyundeca-2,5-dien-1-yl]cyclohexane-1-carboxylic acid"),
]


@pytest.mark.unit
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,expected", RERUN_PINS)
def test_a_kept_rerun_acid_name_is_the_pin(smiles, expected):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (expected, "pin_verified"), row


# the molecules whose non-PIN spellings the certificate would read as covered: the PIN tier names each right
@pytest.mark.unit
@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles,expected", [
    ("OC(=O)Cc1ccccc1", "phenylacetic acid"),                       # not 2-phenylethanoic acid
    ("OC(=O)C(=O)O", "oxalic acid"),                                 # not ethanedioic acid
    ("C/C=C/C(=O)O", "(2E)-but-2-enoic acid"),
    ("C/C=C/C=C/C(=O)O", "(2E,4E)-hexa-2,4-dienoic acid"),
    ("OC(=O)CC(CC(=O)O)CCCC(=O)O", "3-(carboxymethyl)heptanedioic acid"),   # the Blue Book
    ("O=CCCC(=O)O", "4-oxobutanoic acid"),
    ("Cc1ccc(cc1)C(=O)O", "4-methylbenzoic acid"),
    ("OC(=O)c1ccc(cc1)S(=O)(=O)O", "4-sulfobenzoic acid"),
    ("OC(=O)c1ccc(cc1)C1CCCCC1C(=O)O", "4-(2-carboxycyclohexyl)benzoic acid"),
])
def test_the_pin_tier_names_these_acids_right(smiles, expected):
    row = _tiered_namer("pin", "pin").name_tiered(smiles)
    assert (row["name"], row["tier"]) == (expected, "pin_verified"), row
