"""The hydro-locants try of the isotope decorator runs wherever it is reached, inside a run that gave a book spelling too.

It used to stand back while a book-spelling retry was to come, for the name of the retry's mechanical rung. That rung
spells a ring system with no fused name (the fused name of a substituent ring is a book form there), so a labelled
steroid was named on a von Baeyer skeleton ('tetracyclo[8.7.0.0^2,7.0^11,15]heptadecan-14-yl'), and the fused name came
only when some other book spelling added a rung in between. A fully saturated fused ring system takes the fused name with
hydro prefixes: "Fusion nomenclature gives preferred IUPAC names only to compounds having at least two rings of at least
five or more members" (the Blue Book) and "Preferred IUPAC names for the partially saturated and fully saturated
compounds are formed by using 'hydro' prefixes"; a labelled one cites every locant."""
import pytest
from rdkit import Chem

from tests.support.pin_tiers import tier_row
from tests.support.rt_assert import assert_full_rt

pytestmark = [pytest.mark.unit, pytest.mark.opsin_gate]

#: a 2H4 steroid 21-hemisuccinate anion: no P or S group, so no other book spelling adds a rung
_HEMISUCCINATE = ("[2H][C@]12[C@@H](CC[C@@H]3[C@@]1(CC[C@H](C3)O)C)[C@@H]4CC[C@@]([C@]4(C([C@]2([2H])O)([2H])[2H])C)"
                  "(C(=O)COC(=O)CCC(=O)[O-])O")


def test_a_labelled_steroid_is_named_on_its_fused_skeleton():
    row = tier_row(_HEMISUCCINATE, "best-effort")
    name = row["name"]
    assert "hexadecahydro(9,11,12,12-2H4)-1H-cyclopenta[a]phenanthren-17-yl" in name, row
    assert "tetracyclo" not in name, row
    assert row["tier"] == "systematic_verified" and not row["is_pin"], row
    assert_full_rt(name, _HEMISUCCINATE)


def _labelled(smiles):
    from orthonym.rules.isotopes import strip_isotopes
    original = Chem.MolFromSmiles(smiles)
    stripped, label_map = strip_isotopes(original)
    return stripped, original, label_map


def test_the_try_runs_inside_a_run_that_gave_a_book_spelling():
    """A 1,1-dideuterated decalin: the label sits in the hydrogenated fused system."""
    from orthonym.assembly.book_prefixes import note_book_form, watch_book_forms
    from orthonym.rules.isotope_hydro_locants import decorate_with_hydro_locants
    from orthonym.metrics.provenance import wider_tier_ctx
    stripped, original, label_map = _labelled("[2H]C1([2H])CCCC2CCCCC21")
    calls = []
    token = wider_tier_ctx.set(True)        # a wider tier (valid, complete, best-effort)
    try:
        with watch_book_forms() as fired:
            note_book_form()
            decorate_with_hydro_locants(stripped, lambda: calls.append(1) or None, original, label_map)
    finally:
        wider_tier_ctx.reset(token)
    assert fired[0] and calls == [1]


def test_the_try_does_not_run_at_the_pin_tier():
    """Its name is recorded below the PIN, so at the PIN tier it never ships: the try would be work for nothing."""
    from orthonym.rules.isotope_hydro_locants import decorate_with_hydro_locants
    stripped, original, label_map = _labelled("[2H]C1([2H])CCCC2CCCCC21")
    calls = []
    assert decorate_with_hydro_locants(stripped, lambda: calls.append(1) or None, original, label_map) is None
    assert calls == []


@pytest.mark.parametrize("smiles", [
    "[2H]C([2H])([2H])C1CCC2CCCCC2C1",      # the label on a methyl group outside the ring system
    "[2H]CF.C1CCC2CCCCC2C1",                # the label on another component
    "[2H]c1ccc2ccccc2c1.C1CCCCC1",          # a mancude fused system, the sp3 ring elsewhere
    "[2H]C1([2H])CCC12CCNC2",               # a spiro union: one shared atom, no fused system
    "[2H]c1ccc2c(c1)CCCC2",                 # a partly hydrogenated system: its hydro prefixes cite locants
])
def test_the_try_does_not_run_for_a_label_off_a_hydrogenated_fused_system(smiles):
    """Only a label inside a fully saturated fused ring system meets the locant-free hydro prefix; anywhere else the try cannot change
    the name, and on a large molecule it costs a whole set of passes (about 15 s on PubChem rows)."""
    from orthonym.rules.isotope_hydro_locants import decorate_with_hydro_locants
    from orthonym.metrics.provenance import wider_tier_ctx
    stripped, original, label_map = _labelled(smiles)
    calls = []
    token = wider_tier_ctx.set(True)
    try:
        assert decorate_with_hydro_locants(stripped, lambda: calls.append(1) or None, original, label_map) is None
    finally:
        wider_tier_ctx.reset(token)
    assert calls == []
