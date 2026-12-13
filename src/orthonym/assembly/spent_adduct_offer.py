"""The last offer for a mixture whose adduct re-spelling search ran out of OPSIN reads at the best-effort tier.

``rules.adducts._readable_spellings_once`` repairs an adduct name OPSIN cannot read back by re-spelling components
within a budget of reads, and tries the engine spellings of one, two and three components before any floor spelling.
At best-effort many components have an engine spelling of that tier, and their pairs and triples can spend the
budget before the search tries the floor spelling that repairs the join; the complete tier, whose components have no
such engine spelling, reaches it (a 21-part PubChem mixture: read 22 of the complete tier's search, never in the
best-effort one). A later build of the adduct often reads back whole with better names, so the search does not try
again in the naming itself: it holds its start (:func:`hold_spent_adduct`) when the adduct is the whole molecule.
:func:`spent_adduct_row` runs the search once more with the complete tier's spellings, after every other offer of the
tier (``default_tier_offer.default_tier_row_for``): only a molecule left without a name gets it. The row passes the
tier's gate (a full read-back) and is built by the tier's row builder as a general-engine name: systematic_verified,
never a PIN."""
import contextvars
from typing import Dict, Optional

#: a one-item list holding the held search start (shared by the copies of the context the naming makes); set fresh by
#: :func:`clear_spent_adduct` at the start of every outermost naming
_HELD: contextvars.ContextVar = contextvars.ContextVar("orthonym_spent_adduct_held", default=None)


def clear_spent_adduct() -> None:
    """Forget the held start; called with ``default_tier_offer.clear_held``."""
    _HELD.set([None])


def hold_spent_adduct(ordered, named, style: str, flags: dict, expected: str) -> None:
    """Hold the start of a best-effort search that ran out of reads (``ordered`` components, their first ``named``),
    when the adduct of ``ordered`` (``expected``) is the molecule the caller asked about and nothing is held yet.
    Never raises."""
    try:
        held = _HELD.get()
        if held is None or held[0] is not None or not flags.get("general_fallback_unverified"):
            return
        from ..namer import _caller_input
        from .pin_first import _canonical
        caller = _caller_input()
        if caller is not None and _canonical(expected, False) == _canonical(caller, False):
            held[0] = (tuple(ordered), tuple(named), style, dict(flags))
    except Exception:  # noqa: BLE001 - a hold must never break naming
        pass


def held_spent_adduct():
    """The held search start, or None. Read before the offers that name the molecule again (each clears it)."""
    held = _HELD.get()
    return held[0] if held else None


def spent_adduct_row(namer, smiles, start) -> Optional[Dict]:
    """The row of the adduct the complete tier's search makes from ``start`` (:func:`held_spent_adduct`), when its name
    passes the tier's gate with a full read-back and the row builder labels it systematic_verified; else None."""
    if not start or not isinstance(smiles, str) or not getattr(namer, "_general_fallback_unverified", False):
        return None
    ordered, named, style, flags = start
    from ..metrics import provenance as pv
    from ..metrics.abstention import peek_abstention, restore_abstention
    kept_provenance, kept_abstention = pv.get_provenance(), peek_abstention()
    row = None
    try:
        from ..metrics.producer_trail import carried
        from ..namer import _final_opsin_validity_gate
        from ..rules.adducts import _assemble_adduct_name, _readable_spellings_once
        names = _readable_spellings_once(list(ordered), list(named), style,
                                         dict(flags, general_fallback_unverified=False))
        if names == list(named):
            return None
        name = _assemble_adduct_name(names)
        pv.clear_provenance()
        pv.record_source("general_engine")
        if carried(name, _final_opsin_validity_gate(name, smiles)) != name:
            return None
        got = namer._tier_row_and_pin_form(smiles, name, pv.get_provenance())[0]
        if got.get("name") == name and got.get("tier") == "systematic_verified" and got.get("opsin") == "verified":
            row = got
        return row
    except Exception:                       # the offer must never break a naming: the abstention stands
        return None
    finally:
        restore_abstention(kept_abstention)
        if row is None:
            pv.restore_provenance(kept_provenance)
