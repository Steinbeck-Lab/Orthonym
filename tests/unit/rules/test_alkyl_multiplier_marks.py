"""A multiplied alkyl group whose name begins with a multiplying syllable takes enclosing marks: 'di(dodecyl)silane (PIN)'
(the Blue Book), '1,4-di(tridecyl)benzene (PIN)' (the Blue Book), '1,3,5-tri(decyl)cyclohexane (PIN)'
(the Blue Book), heading "Parentheses (round brackets)", rule (c) (the Blue Book). 'docosyl', 'tricosyl' ...
begin with such a syllable as 'dodecyl' does; 'undecyl' and 'henicosyl' read two ways and stay below the PIN; 'icosyl'
begins with no multiplying term, as 'nonyl' does."""
import pytest

from orthonym.assembly.naming_utils import needs_p1634_marks
from orthonym.validation.spelling.checks_alkyl_multiplier_marks import alkyl_multiplier_marks_check
from tests.support.pin_tiers import assert_not_pin_labelled, name_default

FAILS = ["1,2-didecylbenzene", "1,4-didodecylbenzene", "23,33-didocosyl-28,28-diethylpentapentacontane",
         "didocosyl benzene-1,2-dicarboxylate", "4,4'-ditricosyl-2,2'-bipyridine",
         "3,9-diundecyl-2,4,8,10-tetraoxaspiro[5.5]undecane", "di(undecyl) sulfate", "dihenicosyl hydrogen phosphate"]
PASSES = ["di(dodecyl)silane", "1,4-di(tridecyl)benzene", "1,3,5-tri(decyl)cyclohexane", "di(docosyl) benzene-1,2-"
          "dicarboxylate", "tridecylcyclohexane", "tetradecylbenzene", "tricosylbenzene", "tetracosylbenzene",
          "icosylbenzene", "undecylbenzene", "tetratriacontylbenzene", "dihexyl benzene-1,2-dicarboxylate",
          "1-hexadecyl-2-pentadecylbenzene", "diicosyl hydrogen phosphate", "1,2-diicosylbenzene",
          # a second substituent is enclosed anyway (the Blue Book): no multiplier at a word start
          "methyldi(undecyl)phosphane", "dimethyldi(undecyl)silane", "dichlorodi(icosyl)stannane"]


@pytest.mark.parametrize("name", FAILS)
def test_fails(name):
    assert alkyl_multiplier_marks_check(None, name) is not None


@pytest.mark.parametrize("name", PASSES)
def test_passes(name):
    assert alkyl_multiplier_marks_check(None, name) is None


@pytest.mark.parametrize("stem, marks", [("docosyl", True), ("tricosyl", True), ("triacontyl", True), ("dodecyl", True),
                                         ("undecyl", False), ("icosyl", False), ("nonyl", False)])
def test_the_chooser_stems(stem, marks):
    assert needs_p1634_marks(stem) is marks


@pytest.mark.opsin_gate
def test_the_ester_takes_the_marks():
    row = name_default("CCCCCCCCCCCCCCCCCCCCCCOC(=O)C1=CC=CC=C1C(=O)OCCCCCCCCCCCCCCCCCCCCCC")
    assert (row["name"], row["tier"]) == ("di(docosyl) benzene-1,2-dicarboxylate", "pin_verified"), row


@pytest.mark.opsin_gate
def test_two_undecyl_groups_get_no_pin():
    assert_not_pin_labelled("CCCCCCCCCCCC1OCC2(CO1)COC(OC2)CCCCCCCCCCC", "3,9-diundecyl-2,4,8,10-tetraoxaspiro[5.5]undecane")
