"""A re-spelling trial of an adduct name reads the whole join first.

An adduct name ('A—B—C (1/1/1)') that OPSIN cannot read whole although every component reads alone is repaired by
re-spelling components (``rules.adducts._readable_spellings_once``) within a budget of OPSIN reads
(``_READBACK_TRIALS``). A trial almost always fails at the whole join; reading that join first settles a failed trial
in one read, where reading every prefix from the re-spelled component on spent one read each and a 20-part mixture
ran out of the budget after two or three trials (PubChem rows lost since 1.1.0). The trials that pass are the same,
so an adduct the search repairs keeps its spelling.
"""
import pytest

from orthonym.rules import adducts

pytestmark = pytest.mark.unit

_PARTS = ["CCCCCCCCCCO", "CCCCCCCCCO", "CCCCCCCCO", "CCCCCCCO", "CCCCCCO", "CCCCCO", "CCCCO", "CCCO"]


def _search(monkeypatch, blocker: int):
    """Run the search over eight components whose whole join reads only with component ``blocker`` re-spelled;
    every shorter join reads. Returns (spellings, reads)."""
    reads = []

    def reads_back_as(name, expected_smiles):
        reads.append(name)
        words = name.rsplit(" (", 1)[0].split("—")
        return len(words) < len(_PARTS) or words[blocker].endswith("-alt")

    monkeypatch.setattr(adducts, "_adduct_opsin_read", lambda name: None)
    monkeypatch.setattr(adducts, "_component_spellings", lambda smi, primary, style, flags: [(1, primary + "-alt")])
    monkeypatch.setattr(adducts, "_reads_back_as", reads_back_as)
    ordered = [(smi, 1) for smi in _PARTS]
    named = [(f"part{i}", 1) for i in range(len(_PARTS))]
    return adducts._readable_spellings_once(ordered, named, "pin", {}), len(reads)


def test_a_failed_trial_costs_one_read(monkeypatch):
    # the smallest component is re-spelled last: seven failed trials before it, one read each
    spellings, reads = _search(monkeypatch, blocker=7)
    assert [n for n, _c in spellings] == [f"part{i}" for i in range(7)] + ["part7-alt"]
    assert reads == 7 + 7 + 1   # the joins 1..7, seven failed trials, the trial that passes


def test_a_budget_the_old_order_spent_on_three_trials_repairs_the_join(monkeypatch):
    monkeypatch.setattr(adducts, "_READBACK_TRIALS", 16)
    spellings, _reads = _search(monkeypatch, blocker=7)
    assert spellings[7][0] == "part7-alt"
