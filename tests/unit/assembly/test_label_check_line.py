"""The work line of the PIN-label checks (assembly/label_check_line.py; item 5 speed, user decision 2026-12-19).

When a top-level naming has made more than LABEL_CHECK_WORK_LINE ``Orthonym._classify`` calls by its first PIN-label
check, the strict twin and PIN-first are skipped for the whole naming. A skipped twin is a name the twin does not
confirm (its own demotion path), a skipped PIN-first keeps the wider row: a skip never makes a PIN label.
"""
import pytest

from orthonym import Orthonym
from orthonym.assembly import label_check_line as lcl

pytestmark = pytest.mark.unit


def test_a_nested_entry_shares_the_count_and_the_first_decision_holds():
    seen = []

    @lcl.work_scope
    def inner():
        lcl._state.count += 200            # heavy work after the first check
        seen.append(lcl.label_checks_skipped())

    @lcl.work_scope
    def outer():
        seen.append(lcl.label_checks_skipped())     # the first check: count 0, below the line
        inner()

    outer()
    assert seen == [False, False]
    assert lcl._state.count == 200          # the nested entry counted into the outer naming


def test_each_top_level_naming_starts_a_fresh_count_and_decision():
    @lcl.work_scope
    def naming(work):
        lcl._state.count += work
        return lcl.label_checks_skipped()

    assert naming(lcl.LABEL_CHECK_WORK_LINE + 1) is True
    assert naming(0) is False


def test_outside_a_naming_the_checks_run():
    assert lcl.label_checks_skipped() is False


def test_the_entry_methods_and_classify_are_wrapped_once():
    assert getattr(Orthonym._classify, "_label_check_counted", False)
    before = Orthonym.name_tiered
    lcl.install(Orthonym)
    assert Orthonym.name_tiered is before


def _row(namer, smiles):
    row = namer.name_tiered(smiles)
    return row["name"], row["tier"]


@pytest.mark.opsin_gate
@pytest.mark.parametrize("smiles", [
    "CC(=O)OC1=CC=CC=C1C(=O)O",            # aspirin, pin_verified
    "CC(=O)OC1(CCCC1)C(=O)Cl",             # PIN-first picks the PIN tier's row
    "C[N+](C)(C)CC(=O)[O-]",                # a zwitterion drawing
    "[NH3+]CC(=O)[O-]",
])
def test_a_skip_is_the_checks_giving_no_answer(opsin_gate, monkeypatch, smiles):
    from orthonym.cli import _tiered_namer
    from orthonym.assembly import pin_first
    monkeypatch.setattr(lcl, "LABEL_CHECK_WORK_LINE", -1)
    skipped = _row(_tiered_namer("pin", "best-effort"), smiles)
    monkeypatch.setattr(lcl, "LABEL_CHECK_WORK_LINE", 10 ** 9)
    monkeypatch.setattr(Orthonym, "_strict_pin_twin_name", lambda self, s: None)
    monkeypatch.setattr(pin_first, "_pin_tier_row", lambda namer, s: None)
    assert skipped == _row(_tiered_namer("pin", "best-effort"), smiles)


@pytest.mark.opsin_gate
def test_a_skip_never_makes_a_pin_label(opsin_gate, monkeypatch):
    from orthonym.cli import _tiered_namer
    smiles = "CC(=O)OC1(CCCC1)C(=O)Cl"
    name, tier = _row(_tiered_namer("pin", "best-effort"), smiles)
    assert (name, tier) == ("1-carbonochloridoylcyclopentyl acetate", "pin_verified")
    monkeypatch.setattr(lcl, "LABEL_CHECK_WORK_LINE", -1)
    assert _row(_tiered_namer("pin", "best-effort"), smiles)[1] != "pin_verified"


@pytest.mark.opsin_gate
def test_the_count_of_a_naming_does_not_depend_on_the_naming_before(opsin_gate):
    from orthonym.cli import _tiered_namer
    namer = _tiered_namer("pin", "best-effort")
    counts = []
    for smiles in ("CCN(CC)CCNC(=O)c1ccc(N)cc1", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O", "CCN(CC)CCNC(=O)c1ccc(N)cc1"):
        namer.name_tiered(smiles)
        counts.append(lcl._state.count)
    assert counts[0] == counts[2] > 0
