"""Anisole takes no substitution in a PIN ("no substitution on anisole for PINs", the Blue Book; '1-chloro-4-
methoxybenzene (PIN; no substitution on anisole for PINs)', the Blue Book); a multiplicative name on anisole units
substitutes each anisole ring, so it is no PIN either."""
import pytest

from orthonym.validation.spelling.checks_anisole import anisole_substitution_check
from tests.support.pin_tiers import assert_not_pin_labelled

FAILS = ["4,4',4''-methylidynetrianisole", "4,4',4''-nitrilotrianisole", "4,4',4''-(ethene-1,1,2-triyl)trianisole",
         "4-chloroanisole", "2-methoxyanisole", "4,4',4'',4'''-methanetetrayltetraanisole", "(chloro)anisole"]
PASSES = ["anisole", "(2H8)anisole", "(1-13C)anisole", "1,3,5-trinitrobenzene—anisole (1/1)", "1-chloro-4-methoxybenzene"]


@pytest.mark.parametrize("name", FAILS)
def test_substituted_anisole_fails(name):
    assert anisole_substitution_check(None, name) is not None


@pytest.mark.parametrize("name", PASSES)
def test_plain_anisole_passes(name):
    assert anisole_substitution_check(None, name) is None


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles, name", [
    ("COc1ccc(cc1)C(c1ccc(OC)cc1)c1ccc(OC)cc1", "4,4',4''-methylidynetrianisole"),
    ("COc1ccc(cc1)N(c1ccc(OC)cc1)c1ccc(OC)cc1", "4,4',4''-nitrilotrianisole"),
    ("COc1ccc(cc1)C(c1ccc(OC)cc1)=Cc1ccc(OC)cc1", "4,4',4''-(ethene-1,1,2-triyl)trianisole"),
])
def test_trianisole_names_lose_the_false_pin(smiles, name):
    assert_not_pin_labelled(smiles, name)


@pytest.mark.opsin_gate
def test_two_methoxybenzene_units_keep_their_pin():
    from tests.support.pin_tiers import assert_pin_at_both_tiers
    assert_pin_at_both_tiers("COc1ccc(Cc2ccc(OC)cc2)cc1", "1,1'-methylenebis(4-methoxybenzene)")
