"""The best-effort tier's last offer for a mixture whose adduct re-spelling search found no repair
(``assembly.spent_adduct_offer``).

At best-effort many components have an engine spelling of that tier, and the re-spelling search
(``rules.adducts._readable_spellings_once``) spends its reads on pairs and triples of them before it tries the floor
spelling that repairs the join; the complete tier, whose components have none, repairs it and names the mixture. The
search's start is held when the adduct is the whole molecule, and when every other path left the molecule without a
name the complete tier's search runs from it once; its row is a general-engine name (systematic_verified)."""
import pytest

from orthonym import Orthonym
from orthonym.assembly import spent_adduct_offer as offer
from orthonym.cli import _emit_tier_flags
from orthonym.jvm_budget import jvm_slots
from orthonym.rules import adducts

#: a PubChem mixture of eight 3,3,5,5-tetramethyl-1,4,2λ5-oxazaphosphinan-2-ones
MIXTURE = ("CC1(COP(=O)(C(N1)(C)C)C2=CC=C(C=C2)F)C.CC1(COP(=O)(C(N1)(C)C)C2=CC=C(C=C2)Cl)C."
           "CC1(COP(=O)(C(N1)(C)C)C2=CC(=CC=C2)Cl)C.CC1(COP(=O)(C(N1)(C)C)C2=C(C(=CC=C2)Cl)Cl)C."
           "CC1(COP(=O)(C(N1)(C)C)C2=CC=CC(=C2)[N+](=O)[O-])C.CC1(COP(=O)(C(N1)(C)C)C2=CC=CC(=C2)F)C."
           "CC1(COP(=O)(C(N1)(C)C)C2=CC=CC=C2Cl)C.CC1(COP(=O)(C(N1)(C)C)C2=CC(=CC(=C2)Cl)Cl)C")


def _row():
    with jvm_slots(1, purpose="spent-adduct-offer"):
        return Orthonym(style="pin", **_emit_tier_flags("best-effort")).name_tiered(MIXTURE)


@pytest.mark.opsin_gate
def test_the_mixture_is_named_by_the_last_offer():
    row = _row()
    assert (row["tier"], row["opsin"], row["is_pin"], row["name"].count("—")) == ("systematic_verified", "verified",
                                                                                  False, 7)


@pytest.mark.opsin_gate
def test_without_the_offer_the_mixture_has_no_name(monkeypatch):
    monkeypatch.setattr(offer, "spent_adduct_row", lambda namer, smiles, start: None)
    assert _row()["tier"] == "abstain"


@pytest.mark.parametrize("flags,whole,held", [
    ({"general_fallback_unverified": True}, "CCO.CCCO", True),       # best-effort, the whole molecule
    ({"general_fallback_unverified": False}, "CCO.CCCO", False),     # another tier
    ({"general_fallback_unverified": True}, "CCO.CCCO.O", False),    # a part of the molecule
])
def test_a_search_with_no_repair_holds_its_start_only_for_the_molecule_at_best_effort(monkeypatch, flags, whole, held):
    import orthonym.namer as namer_module
    monkeypatch.setattr(adducts, "_adduct_opsin_read", lambda name: None)
    monkeypatch.setattr(adducts, "_component_spellings", lambda smi, primary, style, flags: [])
    monkeypatch.setattr(adducts, "_reads_back_as", lambda name, expected: False)
    monkeypatch.setattr(namer_module, "_caller_input", lambda: whole)
    offer.clear_spent_adduct()
    ordered, named = [("CCO", 1), ("CCCO", 1)], [("ethanol", 1), ("propan-1-ol", 1)]
    assert adducts._readable_spellings_once(ordered, named, "pin", flags) == named
    assert (offer.held_spent_adduct() is not None) is held
