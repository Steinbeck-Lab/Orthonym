"""The isotope decorator run once more on another spelling of the label-free skeleton, when no pass finds a name.

The decorator names the label-free skeleton of a labelled molecule and inserts the nuclide symbols into that name
(``rules.isotopes.decorate_isotopic_name``; "Isotopically substituted compounds", the Blue Book: the
symbols go "before the part of the compound that is isotopically substituted"). Where the skeleton's name is one the
symbols cannot enter at the labelled part -- the 2,5-dioxopyrrolidin-1-yl ester of PubChem 89459415 since 1.2.0, a
phosphate or carbamate ester, two acyloxy groups the labels make unlike -- no candidate reads back and the molecule was
declined, although 1.1.0 named it. The engine's recovery name and the universal floor's spelling of the same skeleton
(``Orthonym._engine_recovery_spelling``, ``t4_coverage._verified_universal_floor``) are built from its atoms as
substituent prefixes on a parent hydride ('2-(dimethylamino)-N-{2-[(2,5-dioxopyrrolidin-1-yl)oxy]-2-oxoethyl}-4-
methylpentanamide'), and the passes then place the symbols ('...-2-(18O)oxo(2H2)ethyl}-4-methylpentan(18O)amide').

It is an offer, not a return: :func:`isotope_skeleton_row` is the last offer of ``assembly/default_tier_offer.py``, made
only when every other path of the best-effort tier (the stereo-composed offer among them: a labelled molecule with stereo
can be named on its stereo-free drawing) has left the molecule without a name, so no name that ships changes. It names
the molecule once more on the tier's own engine with this step admitted (:data:`_ADMITTED`). The name is built on a
general-engine spelling of the skeleton, not on the name of the unmodified compound, so it is recorded below the PIN.
The spellings tried and dropped leave no provenance record.
"""
from __future__ import annotations

import contextvars
from typing import Callable, List, Optional, Tuple

from rdkit import Chem

#: (canonical SMILES of the skeleton, the spelling every skeleton naming of the decorator returns for it) inside
#: :func:`decorate_on_other_spellings`; None outside
_SPELLING: "contextvars.ContextVar[Optional[Tuple[str, str]]]" = contextvars.ContextVar(
    "orthonym_isotope_skeleton_spelling", default=None)
#: True inside the naming pass of :func:`isotope_skeleton_row`: the only place the decorator tries the other spellings
_ADMITTED: "contextvars.ContextVar[bool]" = contextvars.ContextVar("orthonym_isotope_skeleton_admitted", default=False)


def skeleton_spelling(smiles: str) -> Optional[str]:
    """The spelling the block of :func:`decorate_on_other_spellings` gives the skeleton ``smiles``, or None (outside the
    block, and for any other molecule the decorator names inside it: a part, a fragment)."""
    given = _SPELLING.get()
    if given is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return given[1] if mol is not None and Chem.MolToSmiles(mol) == given[0] else None


def _other_spellings(stripped, smiles: str, namer) -> List[str]:
    """The engine's recovery name and the universal floor's spelling of the skeleton, each built with the hang budgets
    of one compound (one whose analysis runs them out is no spelling)."""
    from ..assembly.fragment_naming import PerfBudgetExceeded, own_hang_budgets
    from ..assembly.t4_coverage import _verified_universal_floor
    out: List[str] = []
    for build in (lambda: namer._engine_recovery_spelling(smiles), lambda: _verified_universal_floor(stripped, smiles)):
        try:
            with own_hang_budgets():
                spelling = build()
        except (Exception, PerfBudgetExceeded):
            spelling = None
        if spelling and spelling not in out:
            out.append(spelling)
    return out


def decorate_on_other_spellings(stripped, namer, decorate: Callable[[], Optional[str]]) -> Optional[str]:
    """``decorate()`` once per other spelling of the label-free ``stripped`` skeleton, each given to every skeleton
    naming of the decorator; the first name it finds, recorded below the PIN, or None. Best-effort tier only, and never
    inside its own block."""
    if (not _ADMITTED.get() or _SPELLING.get() is not None
            or not getattr(namer, "_general_fallback_unverified", False)):
        return None
    from ..assembly.fragment_naming import PerfBudgetExceeded
    from ..metrics import provenance as _pv
    smiles = Chem.MolToSmiles(stripped)
    snap = _pv.get_provenance()
    for spelling in _other_spellings(stripped, smiles, namer):
        _pv.restore_provenance(snap)
        token = _SPELLING.set((smiles, spelling))
        try:
            name = decorate()
        except (Exception, PerfBudgetExceeded):
            name = None
        finally:
            _SPELLING.reset(token)
        if name:
            _pv.record_non_pin_label(name, rule="P-82.2.1",
                                     detail="the nuclide symbols sit on a general-engine spelling of the skeleton, not on "
                                            "the name of the unmodified compound")
            return name
    _pv.restore_provenance(snap)
    return None


def isotope_skeleton_row(namer, smiles) -> Optional[dict]:
    """The row of ``namer`` for the labelled ``smiles`` named once more with the decorator's other skeleton spellings
    admitted, when every other path left it without a name; else None. Best-effort tier only; one pass, never inside
    its own pass."""
    if _ADMITTED.get() or not getattr(namer, "_general_fallback_unverified", False):
        return None
    try:
        from ..assembly.default_tier_offer import general_tier_engine
        from ..errors import is_failure_name
        from ..input_mol import handles, smiles_for
        from .isotopes import has_isotopes
        if not isinstance(smiles, str) and handles(smiles):
            smiles = smiles_for(smiles)
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None or not has_isotopes(mol):
            return None
        token = _ADMITTED.set(True)
        try:
            row = general_tier_engine(namer).name_tiered(smiles)
        finally:
            _ADMITTED.reset(token)
    except Exception:                       # the offer must never break a naming: the abstention stands
        return None
    name = row.get("name")
    return row if name and not is_failure_name(name) and row.get("tier") != "abstain" else None
