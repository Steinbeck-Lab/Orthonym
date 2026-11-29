"""Fusion sides are lettered "a for the side numbered '1,2', b for '2,3'" and the fusion takes "the letter as early in
the alphabet as possible" (the Blue Book). With two identical rings either can be the parent, so
'pyrano[3,2-c]pyran' is named 'pyrano[4,3-b]pyran' in a PIN (validation/spelling/checks_fusion_lowest_letter.py).
"""
import pytest

from orthonym.validation.spelling.checks_fusion_lowest_letter import fusion_lowest_letter_check

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", [
    "2H,5H-pyrano[3,2-c]pyran-2-one",
    "(7R,8S)-3,8-dibromo-4,7-dimethoxy-7,8-dimethyl-7,8-dihydro-2H,5H-pyrano[3,2-c]pyran-2-one",
    "furo[3,2-c]furan",
    "hexahydrofuro[3,2-c]furan",
    "thieno[3,2-c]thiophene",
])
def test_a_later_letter_for_identical_rings_is_flagged(name):
    failure = fusion_lowest_letter_check(None, name)
    assert failure is not None and failure.rule == "P-25.3.1.3", name


@pytest.mark.parametrize("name", [
    "2H,5H-pyrano[4,3-b]pyran-2-one",
    "furo[3,2-b]furan",
    "furo[3,4-c]furan",                                # side c both ways
    "pyrrolo[3,4-g]pyrrolizine",                       # a different parent
    "furo[2,3-b]pyrano[3,2-c]pyran",                   # a third component
    "thieno[2,3-b]pyridine",
    "3,4-dihydro-2H,5H-thiopyrano[3,2-c]pyran-5-one",     # pyran is the senior parent (O > S)
    "2H-selenopyrano[3,2-c]pyran",
    "[1]benzofuro[3,2-c]furan",
])
def test_other_names_pass(name):
    assert fusion_lowest_letter_check(None, name) is None, name
