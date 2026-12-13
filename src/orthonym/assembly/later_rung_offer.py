"""The last offer of the best-effort ladder: a later rung's name, when the first rung's name did not read back.

``t4_coverage._best_effort_candidate`` returns the first rung that builds a candidate, read back or not; the namer
then rejects a name OPSIN does not read back in full. Another path of the tier often ships that same name later
(the stereo of '(3S)-N-[3-(2-{(1Z)-2-amino-...}...)]...-carboxamide' reads back after it is composed again), so the
first rung's name stays the answer of the ladder. Where nothing ships it, a later rung may have built a name OPSIN reads
in full: OPSIN reads no stereodescriptor inside a prefix multiplied twice, so the ring-parent rung's name of a
porphyrin with two 2,6-bis[(2S)-2-methoxypropanamido]phenyl groups is unread, and the chain-parent rung's name
('(2S)-1-({2-[...-7-yl]-3-[(2S)-2-methoxypropanamido]phenyl}amino)-2-methoxy-1-oxopropane') is the name the complete
tier ships. The ladder holds that name for the whole molecule (:func:`hold_later_rung`), and :func:`later_rung_row`
offers it after every other offer of the tier (``default_tier_offer.default_tier_row_for``): only a molecule left
without a name gets it, and every name that ships today stays. The row passes the tier's gate (a full read-back) and
is built by the tier's row builder, as a general-engine name: systematic_verified, never a PIN."""
import contextvars
from typing import Dict, Optional

#: a one-item list holding the held name (shared by the copies of the context the naming makes); set fresh by
#: :func:`clear_later_rung` at the start of every outermost naming
_HELD: contextvars.ContextVar = contextvars.ContextVar("orthonym_later_rung_held", default=None)


def clear_later_rung() -> None:
    """Forget the held name; called with ``default_tier_offer.clear_held``."""
    _HELD.set([None])


def later_rung_wanted(mol) -> bool:
    """Whether a later rung's name of ``mol`` could be offered: a best-effort request, no name held yet, and ``mol``
    the molecule the caller asked about (a fragment's ladder, and the complete tier's, hold nothing). Checked before
    the later rungs run, so they cost nothing where their name would not be used. Never raises."""
    try:
        from ..metrics.provenance import best_effort_request_ctx
        held = _HELD.get()
        if held is None or held[0] is not None or not best_effort_request_ctx.get():
            return False
        from ..namer import _caller_input
        from .pin_first import _canonical, _canonical_mol
        caller = _caller_input()
        return caller is not None and _canonical_mol(mol, False) == _canonical(caller, False)
    except Exception:  # noqa: BLE001 - a check must never break naming
        return False


def hold_later_rung(name: str) -> None:
    """Hold ``name``, a later rung's name of the molecule (:func:`later_rung_wanted`) that reads back in full."""
    held = _HELD.get()
    if held is not None and held[0] is None and name:
        held[0] = name


def held_later_rung() -> Optional[str]:
    """The name :func:`hold_later_rung` held in the running naming, or None. Read before the offers that name the
    molecule again: each of those passes is an outermost naming and starts by clearing it."""
    held = _HELD.get()
    return held[0] if held else None


def later_rung_row(namer, smiles, name: Optional[str]) -> Optional[Dict]:
    """The row of ``name``, the held name of ``smiles`` (:func:`held_later_rung`), when the tier's gate reads it back
    in full and the row builder labels it systematic_verified; else None. Best-effort tier only."""
    if not name or not isinstance(smiles, str) or not getattr(namer, "_general_fallback_unverified", False):
        return None
    from ..metrics import provenance as pv
    from ..metrics.abstention import peek_abstention, restore_abstention
    kept_provenance, kept_abstention = pv.get_provenance(), peek_abstention()
    row = None
    try:
        from ..metrics.producer_trail import carried
        from ..namer import _final_opsin_validity_gate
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
