"""A later rung of the best-effort ladder, held when the first rung's name is unread, is the tier's last offer.

OPSIN reads no stereodescriptor inside a prefix multiplied twice, so the ring-parent rung's name of a porphyrin with
two 2,6-bis[(2S)-2-methoxypropanamido]phenyl groups ('7,17-bis{2,6-bis[(2S)-...]phenyl}-...') is unread; the
chain-parent rung after it builds a name OPSIN reads in full. The complete tier, whose ring rung builds nothing, always
shipped that name; best-effort returned the unread rung and left the molecule without a name. The later rung's name is
offered only to a molecule every other path left without a name (``assembly.later_rung_offer``): another path often
ships the first rung's name later, and that name (the amide of '(3S)-N-[3-(...)phenyl]...-1-carboxamide') stays."""
import pytest

from orthonym import Orthonym
from orthonym.assembly import t4_coverage as t4
from orthonym.cli import _emit_tier_flags
from orthonym.jvm_budget import jvm_slots

pytestmark = pytest.mark.opsin_gate

#: PubChem CID 136003692
PORPHYRIN = (
    "C[C@@H](C(=O)NC1=C(C(=CC=C1)NC(=O)[C@H](C)OC)/C/2=C/3\\C=CC(N3)/C(=C\\4/C=C/C(=C(/C5=N/C(=C(\\C6=CC=C2N6)"
    "/C7=C(C=CC=C7OC)OC)/C=C5)\\C8=C(C=CC=C8NC(=O)[C@H](C)OC)NC(=O)[C@H](C)OC)/N4)/C9=C(C=CC=C9OC)OC)OC")
NAME = ("(2S)-1-({2-[(2Z,7Z,11Z,16Z)-17-{2,6-bis[(2S)-2-methoxypropanamido]phenyl}-2,12-bis(2,6-dimethoxyphenyl)-"
        "21,22,23,24-tetraazapentacyclo[16.2.1.1^3,6.1^8,11.1^13,16]tetracosa-1(20),2,4,6(24),7,9,11,14,16,18-decaen-"
        "7-yl]-3-[(2S)-2-methoxypropanamido]phenyl}amino)-2-methoxy-1-oxopropane")


def _row(tier):
    with jvm_slots(1, purpose="t4-later-rung"):
        return Orthonym(style="pin", **_emit_tier_flags(tier)).name_tiered(PORPHYRIN)


@pytest.mark.parametrize("tier", ["best-effort", "complete"])
def test_best_effort_ships_the_name_the_complete_tier_ships(tier):
    row = _row(tier)
    assert (row["name"], row["tier"], row["opsin"]) == (NAME, "systematic_verified", "verified")


def test_a_read_rung_keeps_its_name(monkeypatch):
    """A rung whose name reads back (or that the floor replaced) is the answer: no later rung runs."""
    monkeypatch.setattr(t4, "_run_general_e1", lambda *a: pytest.fail("a later rung ran"))
    chosen = t4._Candidate(name="ethanol", result_obj=None)
    assert t4._verified_later_rung(None, chosen, object(), t4._CASCADE) is chosen


@pytest.mark.parametrize("later,held", [("ethanol", "ethanol"), ("methanol", None)])
def test_an_unread_rung_stays_the_answer_and_a_reading_later_rung_is_held(monkeypatch, later, held):
    """The unread rung's candidate is still the ladder's answer; the first later rung whose name reads back to the
    input is held for the last offer, and nothing is held when none does."""
    from types import SimpleNamespace

    from rdkit import Chem

    from orthonym.assembly import later_rung_offer
    import orthonym.namer as namer_module
    monkeypatch.setattr(t4, "_run_general_e1", lambda *a: t4._Candidate(name=later, result_obj=None))
    from orthonym.metrics.provenance import best_effort_request_ctx
    monkeypatch.setattr(namer_module, "_caller_input", lambda: "CCO")
    later_rung_offer.clear_later_rung()
    chosen = t4._Candidate(name="propan-2-ol", result_obj=None, unverified=True)
    token = best_effort_request_ctx.set(True)
    try:
        with jvm_slots(1, purpose="t4-later-rung"):
            got = t4._verified_later_rung(Chem.MolFromSmiles("CCO"), chosen, SimpleNamespace(), t4._CASCADE)
    finally:
        best_effort_request_ctx.reset(token)
    assert got is chosen and later_rung_offer.held_later_rung() == held


def test_no_later_rung_runs_for_a_fragment_or_another_tier(monkeypatch):
    """The later rungs run only where their name could be offered: the caller's molecule, at best-effort."""
    from types import SimpleNamespace

    from rdkit import Chem

    from orthonym.assembly import later_rung_offer
    import orthonym.namer as namer_module
    monkeypatch.setattr(t4, "_run_general_e1", lambda *a: pytest.fail("a later rung ran"))
    monkeypatch.setattr(namer_module, "_caller_input", lambda: "CCO.CCCO")      # the mixture, not the fragment
    later_rung_offer.clear_later_rung()
    chosen = t4._Candidate(name="propan-2-ol", result_obj=None, unverified=True)
    assert t4._verified_later_rung(Chem.MolFromSmiles("CCO"), chosen, SimpleNamespace(), t4._CASCADE) is chosen
    monkeypatch.setattr(namer_module, "_caller_input", lambda: "CCO")           # the molecule, outside best-effort
    assert t4._verified_later_rung(Chem.MolFromSmiles("CCO"), chosen, SimpleNamespace(), t4._CASCADE) is chosen


@pytest.mark.opsin_gate
def test_a_name_another_path_ships_later_stays():
    """The first rung's amide name is unread at first and ships later through another path; the held later rung's
    name (every group a prefix, on the morpholine) is not offered."""
    smiles = "CC1=C(C=C(C=C1)NC(=O)N2CC[C@H](C2)CC(F)(F)F)C3=CC(=NC(=C3)N4CCOCC4)/C(=C(\\C)/N)/C=NC"
    row = _row_of(smiles, "best-effort")
    assert row["name"].startswith("(3S)-N-[3-(2-{(1Z)-2-amino-1-[(methylimino)methyl]prop-1-en-1-yl}-6-(morpholin-4-yl)")
    assert row["name"].endswith("-3-(2,2,2-trifluoroethyl)pyrrolidine-1-carboxamide")


def _row_of(smiles, tier):
    with jvm_slots(1, purpose="t4-later-rung"):
        return Orthonym(style="pin", **_emit_tier_flags(tier)).name_tiered(smiles)
