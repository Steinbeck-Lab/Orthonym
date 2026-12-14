"""The last offer for a mixture whose joined name the exit gate refused: its parts re-spelled to the drawing.

A part of an adduct is named alone and verified to its full standard InChIKey, which does not see where a mobile
hydrogen or a charge sits: best-effort names the zwitterion NCCN(CC[NH3+])C(=S)[S-] 'bis(2-aminoethyl)carbamodithioic
acid'. Joined into the mixture name, the exit gate refuses it (``namer._candidate_rt_match``: OPSIN reads another
drawing, and the whole-name round trip fails on the protonation sites), and the molecule had no name. The drawn
re-spelling step (``rules.adduct_drawn_respelling``) tries the parts' other spellings until the joined name reproduces
the drawing, but only for a mixture that must reproduce it for another reason (an ion beside a metal, dihydrogen).

This offer names the molecule once more, after every other offer, with that step admitted to every adduct of the whole
molecule; only a molecule the gate refused such an adduct for and that no other path named is offered it, so no name
that ships changes. Best-effort tier only; no pass inside the pass.
"""
import contextvars
from typing import Dict, Optional

#: True once the exit gate refused an adduct of the whole molecule on its whole-name round trip
_SEEN: contextvars.ContextVar = contextvars.ContextVar("orthonym_drawn_adduct_seen", default=False)
#: True inside the pass of :func:`drawn_adduct_row`
_ON: contextvars.ContextVar = contextvars.ContextVar("orthonym_drawn_adduct_on", default=False)


def clear_drawn_adduct() -> None:
    """Forget the refusal; called with the held names at the start of every outermost naming."""
    _SEEN.set(False)


def adduct_full_key_verified(name: str, input_smiles: str) -> bool:
    """The whole-name round trip of the joined adduct ``name`` (``namer._shipped_name_round_trip``); a refusal is noted
    for :func:`drawn_adduct_row`."""
    from ..namer import _shipped_name_round_trip
    if _shipped_name_round_trip(name, input_smiles) == "verified":
        return True
    _SEEN.set(True)
    return False


def drawn_adduct_active() -> bool:
    """Whether the running naming is the pass of :func:`drawn_adduct_row`."""
    return _ON.get()


def drawn_adduct_seen() -> bool:
    """Whether the running naming noted a refusal; read at the top of ``default_tier_row_for``, as the passes of the
    offers before this one are outermost namings that clear it."""
    return _SEEN.get()


def drawn_adduct_row(namer, smiles, seen: bool) -> Optional[Dict]:
    """The row of ``namer`` for ``smiles`` named once more with the drawn re-spelling of every adduct of the whole
    molecule, when the exit gate refused such an adduct (``seen``) and no other path named the molecule; else None."""
    if not seen or _ON.get() or not getattr(namer, "_general_fallback_unverified", False):
        return None
    if getattr(namer, "_forced_parent_rank", 0):
        return None
    from .default_tier_offer import _HELD, general_tier_engine, held_names
    held = held_names()
    token = _ON.set(True)
    try:
        from ..errors import is_failure_name
        from ..rules.adducts import EM_DASH
        alt = general_tier_engine(namer).name_tiered(smiles)
    except Exception:                       # the offer must never break a naming: the abstention stands
        return None
    finally:
        _ON.reset(token)
        _HELD.set(held)
    name = alt.get("name")
    if name and not is_failure_name(name) and alt.get("tier") != "abstain" and EM_DASH in name:
        return alt
    return None
